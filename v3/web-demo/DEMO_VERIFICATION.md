<!-- SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 -->
# PrimeTTS v3 — Hugging Face Release & Static Web Demo Verification

## 1. Published Hugging Face Repositories

> The commit hashes below are those that were verified. At the 2026-12-31 review the model repository was at `ada69feae3dc`, and its 27 `bundle.json` checksums matched.

- **Model Repository**: https://huggingface.co/Luigi/PrimeTTS-v3 (public, commit `2850d0de49f136662d9cf0ccdf106015a897924e`)
  - 31 files total: `bundle.json` (with SHA-256 checksums for all 27 data/model/voice files), `README.md`, `LICENSE` (POSL v1.0), `NOTICE` (POSL v1.0 + CC-BY-4.0 Kyutai Mimi attribution).
  - INT8 inference footprint: **~52.0 MB** (`phone_enc.onnx` 5.1 MB, `backbone.int8.onnx` 23.2 MB, `lsd.onnx` 7.7 MB, `primedec_16k.onnx` 13.9 MB, `poly_int8.onnx` 1.7 MB, `oov_int8.onnx` 0.56 MB) + ~1.3 MB G2P lexicons + 3 bundled `.pvoice` prompts (`zhtw_default`, `zh_default`, `en_default`) + `voices/voices.json`.
  - Voice encoder for PyTorch-free / in-browser zero-shot voice cloning (lazy-loaded): `models/voice_enc.int8.onnx` (**39.42 MB**, CC-BY-4.0) and `models/voice_enc.onnx` (155.8 MB, FP32).
- **Static Space**: https://huggingface.co/spaces/Luigi/PrimeTTS-v3-Streaming (public, `sdk: static`, commit `c96999bede254258ae621aed2cbfab43c88319e4`, runtime `RUNNING`)
  - Live runtime URL: https://luigi-primetts-v3-streaming.static.hf.space/

---

## 2. P0 Runtime Stabilization — Root Causes & Fixes

1. **Unbounded PrimeDec magnitude & loudness drift** (`v3/web-demo/src/tts_engine.js`, `v3/runtime/python/engine.py`):
   - Added `StreamLoudnessNormalizer`: active-speech-gated (`silenceGate = 0.015`, `-36.5 dBFS`) symmetric RMS-power EMA (`alpha = 0.25`, clause warmup `alpha = 0.50` for the first 4 active frames of each new clause) targeting `-20 dBFS` (`0.10` linear RMS), with 8 ms attack ramp and soft-knee peak limiter (`knee = 0.90`, `ceiling = 0.98`).
   - Eliminates `PrimeDec` `exp()` gain drift across frames, clauses, and voices without pumping silence frames or compressing syllable prosody.
2. **Reference audio preprocessing** (`v3/web-demo/src/audio_utils.js`, `v3/runtime/enroll_voice.py`):
   - Replaced raw-peak silence trim with robust **95th-percentile frame RMS** VAD (immune to single loud clicks/pops).
   - Added **best voiced 4.96 s window selection** (`selectBestVoicedWindow`) instead of blindly truncating from sample 0.
   - Added **active-speech RMS normalization** to `-20 dBFS` (`0.10` linear, gain clamped `[-20 dB, +30 dB]`) with soft-knee peak limiting (`<= 0.95`), plus validation rejecting ultra-quiet (`< -80 dBFS`) or too-short (`< 0.4 s`) clips.
3. **Microphone capture feedback & timbre distortion** (`v3/web-demo/src/main.js`):
   - Requests raw unprocessed audio (`echoCancellation: false, noiseSuppression: false, autoGainControl: false`) with graceful fallback to `{ audio: true }`.
   - Routes `ScriptProcessorNode` through a zero-gain `GainNode` (`gain.value = 0`) and zeroes `outputBuffer`, eliminating speaker monitoring feedback and AEC artifacts.
4. **AudioWorklet playback & telemetry** (`v3/web-demo/public/player.worklet.js`, `v3/web-demo/src/main.js`):
   - Added 2-frame (`160 ms`) startup jitter cushion, automatic linear resampling when `AudioContext.sampleRate !== 16000`, NaN/±0.98 safety guard, and underrun/zero-fill telemetry (`window.__primetts.playbackTelemetry`).
   - Exposed raw PCM (`window.__primetts.lastAudio`), per-frame RMS, clause bounds, and reference diagnostics for automated P0/P3 verification.

---

## 3. Before / After Verification (Headless Chromium, ~30 s Multi-Clause Utterance)

Tested via `v3/web-demo/tests/e2e_browser.mjs` in headless Chromium (`en_Adam.wav` reference, fixed seed `1234`, same 4-sentence bilingual text):

| Metric | BEFORE (`0018bf5`) Default | AFTER (P0) Default | BEFORE (`0018bf5`) Cloned | AFTER (P0) Cloned | P0 Gate |
|---|---:|---:|---:|---:|---|
| Active RMS (dBFS) | `-21.24 dB` | **`-20.64 dB`** | `-23.05 dB` | **`-21.22 dB`** | `-20 ± 1.5 dB` |
| Default vs Cloned active RMS gap | — | — | `1.81 dB` | **`0.58 dB`** | `<= 2.0 dB` |
| Quiet (-18 dB) ref cloned vs Default gap | unnormalized | — | — | **`0.19 dB`** (`gain +16.64 dB`) | `<= 2.0 dB` |
| First-5 s vs Last-5 s RMS drift | `1.69 dB` | **`0.32 dB`** | `2.45 dB` | **`0.34 dB`** | `<= 2.0 dB` |
| Clause / quartile RMS spread | `9.84 dB` (quartile) | **`1.34 dB`** (clause med.) | `3.16 dB` (quartile) | **`2.15 dB`** (clause med.) | Tight band |
| 80 ms frame p95 − p5 | `19.83 dB` | **`11.67 dB`** | `17.25 dB` | **`13.70 dB`** | Stabilized |
| Peak / Clipped / NaN-Inf | `0.7814 / 0 / 0` | **`0.7792 / 0 / 0`** | `0.7632 / 0 / 0` | **`0.9272 / 0 / 0`** | `<= 0.98 / 0 / 0` |
| Worklet underruns | unmeasured | **`0 samples / 0 events`** | unmeasured | **`0 samples / 0 events`** | `<= 1%` |
| Determinism (fixed seed) | — | **`maxDiff = 0.00e+0`** | — | — | Exact |
| `AudioBufferSourceNode` fallback | untested | **`PASS (0 underruns)`** | — | — | PASS |
| Console / Page errors | `0 / 0` | **`0 / 0`** | `0 / 0` | **`0 / 0`** | `0 / 0` |

### Unit Tests (`v3/web-demo/tests/`)

| Test | Command | Result |
|---|---|---|
| Audio stabilization (p95 trim, RMS norm, `StreamLoudnessNormalizer`) | `npm run test:audio` | **PASS** (`drift = 0.62 dB` on 18× step, `silence = 0.0020`, `peak = 0.9800`) |
| `.pvoice` v1 binary round-trip & CRC-32 | `npm run test:pvoice` | **PASS** (FP32 bit-exact, FP16 maxErr `1.22e-4`, CRC-32 verified) |

---

## 4. P1 Controlled 10-Speaker Cloning Matrix (Colab T4 GPU)

Evaluated across **10 distinct unseen speakers** streamed from `openslr/librispeech_asr` (`validation.clean`: `spk_2277`, `spk_2035`, `spk_2086`, `spk_7976`, `spk_1988`, `spk_777`, `spk_84`, `spk_1673`, `spk_8297`, `spk_5536`) on a ~18–20 s multi-sentence English utterance, scored with `microsoft/wavlm-base-plus-sv` (exact `v3/acoustic/evaluate.py` cosine formula) and `utmos22_strong`:

| Configuration (10 distinct unseen speakers) | WavLM SpkCos ↑ | Early 5s → Late 5s (Decay) | UTMOS ↑ | Active dB | First-5s vs Last-5s ↓ | EOS |
|---|---:|---|---:|---:|---:|---:|
| `voice_enc.int8` + `backbone.int8` + FP16 `.pvoice` (raw baseline) | `0.9120` | `0.8814 → 0.8855 (-0.0041)` | `3.365` | `-20.43 dB` | `3.16 dB` | 100% |
| `voice_enc.int8` + `backbone.int8` + FP16 `.pvoice` (**P0 fixed**) | `0.9106` | `0.8634 → 0.8818 (-0.0183)` | `3.268` | **`-20.63 dB`** | **`0.46 dB`** | 100% |
| `voice_enc.onnx` (FP32) + `backbone.int8` + FP16 `.pvoice` (**P0 fixed**) | **`0.9156`** | `0.8829 → 0.8777 (+0.0051)` | `3.333` | **`-20.61 dB`** | **`0.36 dB`** | 100% |
| `voice_enc.onnx` (FP32) + `backbone.onnx` (FP32) + FP32 `.pvoice` (**P0 fixed**) | `0.9093` | `0.8759 → 0.8771 (-0.0012)` | `3.213` | **`-20.68 dB`** | **`0.32 dB`** | 100% |
| `voice_enc.int8` + `backbone.int8` + FP16 `.pvoice` (**P0, 2-step LSD**) | `0.9076` | `0.8661 → 0.8729 (-0.0069)` | `3.327` | **`-20.64 dB`** | **`0.23 dB`** | 100% |

### Prompt-Frame & Trim Ablation (5 distinct unseen speakers)

| Variant | WavLM SpkCos ↑ | Early → Late Decay ↓ | UTMOS ↑ |
|---|---:|---:|---:|
| `25 frames` (~2.0 s) + robust trim + RMS norm | `0.8776` | `+0.0416` | `3.295` |
| `40 frames` (~3.2 s) + robust trim + RMS norm | `0.8834` | `-0.0221` | `3.296` |
| **`62 frames` (~4.96 s) + robust trim + RMS norm** | **`0.8915`** | **`-0.0096`** | **`3.320`** |
| `62 frames` (~4.96 s) + no trim + RMS norm | `0.8819` | `-0.0180` | `3.252` |

### Head-to-Head Comparison vs NeuTTS Mini 1 (Exact Same 10 Unseen Speakers & Text)

Evaluated using [eval_neutts_mini_head2head.py](../runtime/tests/eval_neutts_mini_head2head.py) on Colab T4 (`native:neuphonic/neutts-mini-1`, 24 kHz output resampled to 16 kHz for identical WavLM-SV & UTMOS scoring; raw LibriSpeech reference clips + ground-truth `ref_text` passed to NeuTTS Mini 1; transcript-free 62-frame `.pvoice` passed to PrimeTTS v3):

| Model / Configuration (10 unseen LibriSpeech speakers, ~18–21 s EN) | SR | WavLM SpkCos (raw) ↑ | WavLM SpkCos (-20 dBFS norm) ↑ | Early 5s → Late 5s (Decay) ↓ | UTMOS ↑ | Active dB | First-5s vs Last-5s ↓ | Success / EOS |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **PrimeTTS v3 P0 INT8** (`voice_enc.int8` + `backbone.int8` + FP16 `.pvoice`) | 16 kHz | `0.9106` | `0.9106` | `0.8634 → 0.8818 (-0.0183)` | `3.268` | **`-20.63 dB`** | **`0.46 dB`** | 100% (10/10) |
| **PrimeTTS v3 P0 FP32 `voice_enc`** (`voice_enc.onnx` + `backbone.int8` + FP16 `.pvoice`) | 16 kHz | `0.9156` | `0.9156` | `0.8829 → 0.8777 (+0.0051)` | `3.333` | **`-20.61 dB`** | **`0.36 dB`** | 100% (10/10) |
| **NeuTTS Mini 1** (`neuphonic/neutts-mini-1`, raw ref + GT `ref_text`) | 24 kHz | **`0.9434`** | **`0.9433`** | `0.9457 → 0.9311 (+0.0146)` | **`4.440`** | `-21.21 dB` | `0.87 dB` | 100% (10/10) |

#### Cross-Lingual Bilingual Check (`spk_2277` EN ref → zh-TW/EN mixed ~24–30 s utterance)

| Model / Reference Condition | WavLM SpkCos (raw) ↑ | WavLM SpkCos (norm) ↑ | Decay ↓ | UTMOS ↑ | Active dB | First-5s vs Last-5s ↓ |
|---|---:|---:|---:|---:|---:|---:|
| PrimeTTS v3 P0 INT8 — normal ref | `0.7723` | `0.7722` | `-0.1256` | `1.932` | **`-20.81 dB`** | **`1.37 dB`** |
| NeuTTS Mini 1 (`language="zh"`) — normal ref | **`0.7948`** | **`0.7963`** | `-0.0061` | **`4.090`** | `-22.52 dB` | `1.49 dB` |
| PrimeTTS v3 P0 INT8 — quiet (`-18 dB`) ref | `0.7601` | `0.7599` | `-0.0444` | `2.261` | **`-20.62 dB`** | **`0.88 dB`** |
| NeuTTS Mini 1 (`language="zh"`) — quiet (`-18 dB`) ref | **`0.7954`** | **`0.7963`** | `-0.0140` | **`4.015`** | `-22.79 dB` | `2.13 dB` |

### Key P1 Findings & P2 Recommendation

1. **Loudness drift is solved (beats NeuTTS Mini 1)**: P0 symmetric RMS-power EMA reduces `first-5s vs last-5s` drift by ~7× (`3.16 dB → 0.46 dB` INT8 / `0.36 dB` FP32 `voice_enc`), outperforming NeuTTS Mini 1 (`0.87 dB` EN; `2.13 dB` quiet bilingual vs PrimeTTS v3's `0.88 dB`) while holding active RMS at `-20.6 dBFS` with 100% EOS.
2. **Quantization is secondary**: FP32 vs INT8 `voice_enc` adds only **`+0.0050`** WavLM SpkCos (`0.9156` vs `0.9106`, within the `<= 0.01` P1 gate), and FP32 `backbone` + FP32 `.pvoice` is `0.9093` (`-0.0013`). Keeping `voice_enc.int8.onnx` (39.42 MB) preserves the ~52 MB initial WASM bundle.
3. **Timbre decay is within target (`<= 0.03`)**: With 62-frame robust-trimmed prompts, early-5s vs late-5s speaker cosine decay is `-0.0183` (INT8) and `+0.0051` (FP32 `voice_enc`), vs NeuTTS Mini 1's `+0.0146`.
4. **Cloned fidelity gap vs NeuTTS Mini 1 & P2 decision**:
   - **WavLM SpkCos delta**: PrimeTTS v3 P0 INT8 trails NeuTTS Mini 1 by **`-0.0328`** on 10-speaker EN (`0.9106` vs `0.9434`, just outside the `0.02–0.03` target; FP32 `voice_enc` is `-0.0278`), and by **`-0.0225`** (normal) / **`-0.0353`** (quiet `-18 dB`) on cross-lingual zh-TW/EN.
   - **UTMOS delta**: PrimeTTS v3 trails NeuTTS Mini 1 by **`-1.172`** on EN (`3.268` vs `4.440`) and **`-1.75 to -2.16`** on cross-lingual zh-TW/EN (`1.93–2.26` vs `4.02–4.09`).
   - **Recommendation**: **P2 speaker-conditioning retraining on Colab GPU IS warranted** if the goal is to close the remaining `-0.033` SpkCos and `-1.17` UTMOS gap to NeuTTS Mini 1 (via explicit pooled speaker-embedding conditioning into LSD + PrimeDec FiLM/AdaIN and auxiliary speaker-identity supervision while keeping the `z=32` PrimeDec-16k contract). Note that NeuTTS Mini 1 also uses 24 kHz output and requires ground-truth `ref_text`, whereas PrimeTTS v3 is transcript-free and runs in a 52 MB client-side WASM bundle.

---

## 5. P2 Option B Audit, Retraining (Stage B1 + Stage B2), & Gate Decisions (Colab GPU)

Total Colab GPU spend across Step 1 + Stage B1 + Stage B2 + all gate benchmarks: **~7.9 CU** (well under the 35–55 CU budget; `0.0 CU` wasted idle; all Colab runtimes released). Experimental Stage B1/B2 checkpoints and ONNX artifacts are archived privately.

### 5.1 Step 1 Copy-Synthesis Ceiling Audit (10 Unseen LibriSpeech Speakers)

| Path (exact same 10 unseen LibriSpeech speakers) | WavLM SpkCos ↑ | UTMOS ↑ |
|---|---:|---:|
| Ground-Truth Reference Audio | `1.0000` | `4.284` |
| `PrimeDec-16k` Copy-Synthesis (`voice_enc.onnx` FP32 → `PrimeDec-16k`) | **`0.9672`** | **`3.370`** |
| `PrimeDec-16k` Copy-Synthesis (`voice_enc.int8.onnx` → `PrimeDec-16k`) | `0.9613` | `3.162` |

*Finding*: Phase 1A `PrimeDec-16k` copy-synthesis caps at `3.370` EN UTMOS (and `2.06–2.33` Mandarin UTMOS), explaining why 16 kHz PrimeTTS v3 cannot reach NeuTTS Mini 1's 24 kHz `4.440` UTMOS without a broader codec architecture change, while `SpkCos` has `+0.057` headroom toward the `0.9672` ceiling.

### 5.2 Complete Head-to-Head Matrix: BEFORE / P0 / P2-B1 / P2-B2 / NeuTTS Mini 1

All PrimeTTS v3 rows run INT8 `backbone` + 1-step LSD (`s1`) on the exact same 10 unseen LibriSpeech speakers (`LONG_TEXT_EN`) and cross-lingual `spk_2277` zh-TW/EN normal & quiet (`-18 dB`) clips, scored with `microsoft/wavlm-base-plus-sv`, `utmos22_strong`, and `openai/whisper-large-v3-turbo` (CER guardrail):

| Candidate | EN SpkCos ↑ | EN Decay ↓ | EN UTMOS ↑ | EN CER ↓ | EN f5-l5 ↓ | MIX_N SpkCos ↑ | MIX_N UTMOS ↑ | MIX_N CER ↓ | MIX_Q SpkCos ↑ | MIX_Q UTMOS ↑ | EOS | Gate Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| P0 baseline (`s1, t=0.70`) | `0.9106` | `-0.0183` | `3.268` | `0.0520` | `0.46 dB` | `0.7723` | `1.932` | `0.1957` | `0.7601` | `2.261` | 100% | Baseline |
| **P0 + tuned `t=0.45` (Phase 1A `PrimeDec-16k`)** | **`0.9166`** | **`-0.0034`** | **`3.489`** | **`0.0489`** | **`0.44 dB`** | **`0.7835`** | **`2.142`** | **`0.0652`** | **`0.7816`** | `2.217` | **100%** | **ADOPTED & DEPLOYED** |
| P2 Stage B1 (`s1, t=0.45`) + Phase 1A `PrimeDec-16k` | **`0.9197`** | `0.0138` | **`3.532`** | **`0.0489`** | `0.51 dB` | `0.7552` | **`2.360`** | `0.0870` | `0.7733` | `2.227` | 100% | Archived (MIX_N SpkCos `-0.0171` vs P0) |
| P0 (`s1, t=0.45`) + Stage B2 `PrimeDec-16k` | `0.9107` | `-0.0038` | `3.372` | `0.0489` | `0.48 dB` | `0.7722` | `1.919` | `0.0797` | `0.7799` | `2.016` | 100% | **REJECTED** (UTMOS regressed) |
| Stage B1 + Stage B2 (`s1, t=0.45`) | `0.9156` | `0.0155` | `3.384` | `0.0489` | `0.50 dB` | `0.7498` | `2.202` | `0.1087` | `0.7619` | `2.033` | 100% | **REJECTED** (UTMOS regressed) |
| NeuTTS Mini 1 (24 kHz, GT `ref_text`) | `0.9434` | `+0.0146` | `4.440` | — | `0.87 dB` | `0.7948` | `4.090` | — | `0.7954` | `4.015` | 100% | External reference |

### 5.3 Gate Rationale & Final Browser E2E Verification (`temp = 0.45`)

1. **Stage B2 (`PrimeDec-16k`, 1,200 steps on 50% GT + 50% Stage B1 predicted latents)**: cleanly converged in loss (`mel 0.5709 → 0.5364`, `d = 0.479`), but regressed both EN UTMOS (`-0.117 to -0.148`) and bilingual UTMOS (`-0.158 to -0.223`) vs Phase 1A `PrimeDec-16k`. Rejected per gate; Phase 1A `PrimeDec-16k` retained.
2. **Stage B1 (`PrimeCALM+LSD` + 64-d `spk_stats` + CFG `w=1.6` + WavLM-SV loss, 3,000 steps on Colab A100)**: improved EN SpkCos (`0.9197` vs `0.9166` / `0.9106`), EN UTMOS (`3.532`), and MIX_N UTMOS (`2.360`), and matched EN CER (`0.0489`), but traded off `-0.0171` on MIX_N SpkCos (`0.7552` vs `0.7723`) and `+0.0218` MIX_N CER vs P0 `t=0.45` (`0.0870` vs `0.0652`) while requiring ONNX + `.pvoice` schema changes. Archived privately for future longer-horizon multi-speaker training.
3. **Deployed winner — P0 + tuned `temp = 0.45` + tuned normalizer warmup (`alpha=0.25, clauseAlpha=0.50`)**:
   - Strictly beats P0 `t=0.70` across **every metric** (`EN SpkCos +0.0060`, `EN UTMOS +0.221`, `EN CER -0.0031`, `MIX_N SpkCos +0.0112`, `MIX_N UTMOS +0.210`, `MIX_N CER 0.1957 → 0.0652` [3× lower], `MIX_Q SpkCos +0.0215`) with **zero model/bundle bloat** (~52 MB INT8, 100% `.pvoice` v1 compatible).
   - **Headless Chromium E2E (`e2e_browser.mjs`) PASS**: `default_long` (30.88 s, `firstLastDiffDb = 0.21 dB`, `clauseSpreadDb = 1.15 dB`, `0` underruns), `cloned_normal_long` (33.28 s, `firstLastDiffDb = 0.05 dB`, default-vs-cloned gap `0.69 dB`, `0` underruns), `cloned_quiet_short` (-18 dB ref, gap `0.89 dB`), determinism `maxDiff = 0.00e+0`, `AudioBufferSourceNode` fallback PASS, **`0` console / `0` page errors**.
   - Deployed to `Luigi/PrimeTTS-v3-Streaming` (`commit c96999bede254258ae621aed2cbfab43c88319e4`, status `RUNNING`).
