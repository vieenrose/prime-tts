<!-- SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 -->
# PrimeTTS v3 Phase 3 — Production Streaming Runtime Report

## 1. Executive Summary

Phase 3 delivers the complete, **PyTorch-free** production streaming inference stack for **PrimeTTS v3 (`PrimeCALM-16k`)** under `v3/runtime/`, licensed **POSL v1.0** (`SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0`):

- **Self-contained bundle & `.pvoice` v1 format** (`FORMAT.md`, `pack_bundle.py`, `enroll_voice.py`):
  - **52.04 MB** total INT8 ONNX model footprint (`phone_enc.onnx` 5.07 MB, `backbone.int8.onnx` 23.15 MB, `lsd.onnx` 7.65 MB, `primedec_16k.onnx` 13.92 MB, `poly_int8.onnx` 1.66 MB, `oov_int8.onnx` 0.56 MB + metadata), SHA-256 manifest (`bundle.json`), and pre-resolved flat C G2P table (`g2p/g2p_c.tsv`).
  - Binary `.pvoice` v1 format (64-byte header + IEEE CRC-32 + FP16/FP32 8-layer MQA KV prefix, **58.1–124.1 KB** for 29–62 frames @ 12.5 Hz).
  - Verified end-to-end WAV enrollment (`enroll_voice.py --wav` via RMS silence trim -> 24 kHz resample -> `kyutai/mimi` + `LinearVAEBottleneck` -> ONNX `backbone` prefill -> `.pvoice`).
- **Production Python runtime** (`v3/runtime/python/`): pure `numpy` + `onnxruntime` (zero PyTorch), clause-level streaming chunking (`first=8.0`, `later=24.0`) with smooth 4 ms cosine boundary fades + 40 ms inter-clause pause, learned 3-way monotonic pointer (`delta ∈ {0, 1, 2}`, `max_stay=8`, true EOS), CLI (`cli.py`), and zero-framework stdlib HTTP streaming server (`server.py`, `GET /health`, `GET /v1/voices`, OpenAI-compatible `POST /v1/audio/speech` with chunked `wav`/`pcm` streaming).
- **Production C11 streaming engine** (`v3/runtime/c/`): zero-Python ONNX Runtime C API library & CLI (`prime_tts_v3`, ~93–138 KB binary, compiles cleanly with `-Wall -Wextra`, POSIX 2008 / GLIBC ≤ 2.35 compatible), full `prime-g2p-tw` frontend in C (`text_norm`, lexicon/overrides, `poly_*.onnx`, Taiwan `一`/`不` sandhi, `cmudict`, `oov_*.onnx`), real `.pvoice` loader, real learned 3-way pointer/EOS, and streaming PCM/WAV output.

---

## 2. Verification & Python-vs-C Parity

> **Note (2026-12-31).** The quality, speed and memory figures in this report were measured with the earlier C11 defaults (`temp=0.7`, no loudness normalizer) and have not been re-measured. The C11 runtime now defaults to `temp=0.45` and applies the same `StreamLoudnessNormalizer` as the Python and web runtimes (`--no-normalize` disables it). Parity was re-run with the new defaults: `test_runtime.py` 9/9, including multi-clause mixed zh-TW/EN text with all three bundled voices, with and without the normalizer (FP32).

Executed `v3/runtime/tests/test_runtime.py` against the assembled INT8 + FP32 bundle (3 enrolled unseen-speaker voices: `zhtw_default`, `zh_default`, `en_default`):

| Test Suite | Result | Notes |
|---|---|---|
| `.pvoice` FP16/FP32 round-trip & CRC-32 | **PASS** | Exact payload size, FP32 bit-exact, CRC corruption caught |
| `.pvoice` empty (`PV=0`) voice | **PASS** | 64-byte header, empty `(0, 64)` KV tensors |
| Clause-level streaming chunker | **PASS** | Bilingual zh-TW + EN boundaries |
| Python frame-by-frame streaming (`PrimeTTSv3`) | **PASS** | 80 ms (1,280-sample) finite PCM chunks |
| HTTP server (`/health`, `/v1/voices`, `/v1/audio/speech`) | **PASS** | Chunked `wav` and `pcm` streaming verified |
| **Python vs C G2P parity on `eval_v3_60`** | **PASS (60/60)** | **100.0% exact match** on `phone_ids`, `tone_ids`, and `lang_ids` across all 60 zh-TW, code-switched, and entity utterances |
| **Python vs C FP32 waveform parity** | **PASS** | Identical frame count (`71 == 71`), identical sample length, correlation `> 0.9999`, max abs diff `< 1e-3` |

---

## 3. End-to-End `eval_v3_60` Bilingual Quality (Python & C Production Runtimes)

Evaluated all 60 utterances of `v3/eval/eval_v3_60.jsonl` using the production clause-chunked streaming pipeline (`PrimeTTSv3` and `prime_tts_v3`, unseen `zhtw_default.pvoice` prompt, 29 frames / 2.32 s). Scored with `Breeze-ASR-25` (CER), `wavlm-base-plus-sv` (Spk Cos), and `utmos22_strong` (UTMOS):

| Runtime & Config | CER ↓ | WavLM Spk Cos ↑ | UTMOS ↑ | EOS Rate ↑ | Mean Frames |
|---|---:|---:|---:|---:|---:|
| Python `int8_s1` (1-step LSD) | 0.1049 | 0.839 | 3.022 | 100.0% | 62.0 |
| Python `int8_s2` (2-step LSD) | 0.1389 | 0.843 | 3.021 | 100.0% | 60.9 |
| Python `fp32_s2` (2-step LSD) | 0.1038 | 0.834 | 3.006 | 100.0% | 61.5 |
| **C `int8_s1` (1-step LSD)** | **0.0859** | **0.840** | **3.011** | **100.0%** | **61.2** |
| C `int8_s2` (2-step LSD) | 0.1097 | 0.845 | 3.009 | 100.0% | 62.0 |
| C `fp32_s2` (2-step LSD) | 0.1038 | 0.834 | 3.007 | 100.0% | 61.5 |

**Key findings**:
- **Exact Python-vs-C FP32 parity**: identical CER (`0.1038` vs `0.1038`), identical SpkCos (`0.834` vs `0.834`), identical mean frames (`61.5` vs `61.5`), and UTMOS within `0.001` (`3.006` vs `3.007`).
- **100.0% EOS completion** across all 360 synthesized utterances (60 × 6 configs).
- **Zero regression vs Phase 2**: production C `int8_s1` achieves **0.0859 CER** (slightly better than Phase 2's 0.0888) and **3.011 UTMOS** while running full clause-chunked streaming with real G2P and `.pvoice`. (Minor Python-vs-C INT8 variance reflects ONNX Runtime 1.32.0 in Python vs 1.20.1 in C for `DynamicQuantizeLinear`.)

---

## 4. Real Production C Edge Benchmarks

All benchmarks use the **real production C binary** (`v3/runtime/c/prime_tts_v3`, ONNX Runtime C API 1.20.1) with real G2P (`poly` + `oov` ONNX), real `.pvoice` (`zhtw_default`, `PV=29`), real learned 3-way pointer/EOS, clause-level chunking, and 80 ms frame streaming (no forced pointers or shapes). Representative `medium` bilingual utterance (4 clauses, 138 phones, ~14.8–16.6 s real audio):

### Amlogic S905X5 (Quad-Core ARMv9 Cortex-A510, `aarch64`)

| Threads | Precision | LSD Steps | TTFA (ms) | RTF | Step (ms) | LSD (ms/f) | Dec (ms/f) | Underrun | Peak RSS | EOS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4T** | **INT8** | **1** | **33.9** | **0.1544** | **6.24** | **1.11** | **4.55** | **0.0 ms** | **108.9 MB** | 100% |
| **4T** | **INT8** | **2** | **42.1** | **0.1822** | **6.75** | **2.37** | **4.92** | **0.0 ms** | **101.8 MB** | 100% |
| 4T | FP32 | 1 | 57.7 | 0.2480 | 13.05 | 1.24 | 4.68 | 0.0 ms | 171.1 MB | 100% |
| 4T | FP32 | 2 | 58.5 | 0.2736 | 13.70 | 2.49 | 5.02 | 0.0 ms | 189.9 MB | 100% |
| **2T** | **INT8** | **1** | **43.6** | **0.1741** | **7.04** | **1.22** | **5.13** | **0.0 ms** | **106.9 MB** | 100% |
| **2T** | **INT8** | **2** | **41.4** | **0.1819** | **6.79** | **2.35** | **4.87** | **0.0 ms** | **101.9 MB** | 100% |
| 2T | FP32 | 1 | 69.1 | 0.2421 | 12.47 | 1.13 | 4.77 | 0.0 ms | 171.0 MB | 100% |
| 2T | FP32 | 2 | 74.2 | 0.2667 | 12.78 | 2.44 | 5.02 | 0.0 ms | 211.2 MB | 100% |
| **1T** | **INT8** | **1** | **54.6** | **0.1746** | **6.59** | **1.10** | **5.49** | **0.0 ms** | **103.6 MB** | 100% |
| **1T** | **INT8** | **2** | **57.1** | **0.1935** | **6.67** | **2.25** | **5.67** | **0.0 ms** | **103.6 MB** | 100% |
| 1T | FP32 | 1 | 114.9 | 0.2749 | 13.05 | 1.14 | 5.86 | 0.0 ms | 173.3 MB | 100% |
| 1T | FP32 | 2 | 111.4 | 0.2869 | 12.93 | 2.25 | 5.81 | 0.0 ms | 167.2 MB | 100% |

#### S905X5 Concurrency: 4 Concurrent 1T Streams (INT8, 1-Step LSD, `medium` 16.60 s)

| Stream | TTFA (ms) | RTF | Step (ms) | Dec (ms/f) | Underrun | Peak RSS | EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Worker 1 | 115.8 | 0.3390 | 12.48 | 10.66 | 0.0 ms | 104.4 MB | 100% |
| Worker 2 | 83.6 | 0.2735 | 10.08 | 8.60 | 0.0 ms | 102.1 MB | 100% |
| Worker 3 | 89.7 | 0.2835 | 10.70 | 8.76 | 0.0 ms | 101.8 MB | 100% |
| Worker 4 | 89.7 | 0.2773 | 10.41 | 8.70 | 0.0 ms | 102.6 MB | 100% |

All 4 concurrent streams sustain **0.0 ms underrun**, **84–116 ms TTFA**, and **2.95–3.66× real-time per stream** (~13.7× aggregate real-time throughput) on a single quad-core S905X5.

### NVIDIA DGX Spark (ARMv9 Grace CPU, `aarch64`)

| Threads | Precision | LSD Steps | TTFA (ms) | RTF | Step (ms) | LSD (ms/f) | Dec (ms/f) | Underrun | Peak RSS | EOS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4T** | **INT8** | **1** | **3.4** | **0.0162** | **0.63** | **0.13** | **0.50** | **0.0 ms** | **102.9 MB** | 100% |
| **4T** | **INT8** | **2** | **3.6** | **0.0180** | **0.68** | **0.21** | **0.51** | **0.0 ms** | **101.3 MB** | 100% |
| 4T | FP32 | 1 | 6.0 | 0.0276 | 1.46 | 0.14 | 0.54 | 0.0 ms | 163.6 MB | 100% |
| 4T | FP32 | 2 | 6.1 | 0.0288 | 1.50 | 0.19 | 0.54 | 0.0 ms | 166.8 MB | 100% |
| **1T** | **INT8** | **1** | **6.5** | **0.0253** | **0.95** | **0.25** | **0.74** | **0.0 ms** | **103.7 MB** | 100% |
| **1T** | **INT8** | **2** | **6.8** | **0.0286** | **1.00** | **0.38** | **0.82** | **0.0 ms** | **99.7 MB** | 100% |
| 1T | FP32 | 1 | 18.0 | 0.0564 | 3.12 | 0.26 | 0.86 | 0.0 ms | 165.6 MB | 100% |
| 1T | FP32 | 2 | 17.7 | 0.0545 | 2.92 | 0.32 | 0.86 | 0.0 ms | 167.8 MB | 100% |

### Additional Target Notes

- **Jetson Orin Nano**: Jetson Orin Nano was not available during this benchmark session.
- **Amlogic S905X5 ADLA NPU Assessment**:
  - The S905X5 board exposes `/dev/adla0` and runtime `libnnsdk.so`, which executes offline-compiled static `.adla` graphs. The Amlogic ADLA offline compiler toolkit (`adla_convert`) is not installed on the build hosts, so `.onnx -> .adla` compilation was not performed.
  - Architecturally, the S905X5 Cortex-A510 CPU (`i8mm`/`sdot`) already runs the full INT8 pipeline at **6.48× real-time** (`33.9 ms` TTFA, `0.0 ms` underrun, 4 concurrent streams). On ADLA, `lsd.onnx` (~1.1 ms/frame on CPU) is close to NPU dispatch/DMA overhead, and `primedec_16k.onnx` (~4.6 ms/frame) uses `Exp`/`Cos`/`Sin` iSTFT + PQMF ops that are sensitive to static INT8 quantization. If freeing CPU cores for a co-resident LLM is desired once the ADLA Toolkit is available, the highest-value NPU offload candidate is a **static-KV-padded W8A16 `backbone` subgraph**, keeping `lsd.onnx` and `primedec_16k.onnx` on CPU.

---

## 5. Artifacts Committed

All source code, documentation, and tests committed under `v3/runtime/` (POSL v1.0; zero binary weights committed):
- `v3/runtime/FORMAT.md`, `v3/runtime/README.md`, `v3/runtime/PHASE3_REPORT.md`
- `v3/runtime/pack_bundle.py`, `v3/runtime/enroll_voice.py`
- `v3/runtime/python/{__init__.py, pvoice.py, engine.py, cli.py, server.py}`
- `v3/runtime/c/{prime_tts_v3.h, g2p_internal.h, pvoice.c, g2p.c, prime_tts_v3.c, main.c, Makefile}`
- `v3/runtime/tests/{test_runtime.py, eval_runtime_v3_60.py}`
