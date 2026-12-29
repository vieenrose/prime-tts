# PrimeTTS v3 (`PrimeCALM-16k`)

**PrimeTTS v3** is a lightweight, **Apache-2.0** causal streaming Text-to-Speech (TTS) architecture for bilingual **Taiwan Mandarin (`zh-TW`) + English** synthesis at **16 kHz**, designed to run in real time on edge ARM CPUs (**Jetson Nano**, **Amlogic S905X5**, and **DGX Spark**).

> Looking for the legacy **PrimeTTS v2.1** Jetson Nano C/CUDA runtime? See the [`custom-runtime`](https://github.com/vieenrose/prime-tts/tree/custom-runtime) branch.

## Design Targets

- **16 kHz causal streaming** at a **12.5 Hz** latent frame rate (80 ms per frame) with low time-to-first-audio (TTFA) and < 180 MB peak RSS.
- **Edge CPU-first**: runs via ONNX Runtime (`numpy` + `onnxruntime` or C API) with no PyTorch, `transformers`, `g2pW`, or `espeak-ng` at inference time.
- **Bilingual `zh-TW` + English**: Taiwan-standard Bopomofo polyphone disambiguation, mixed-language text normalization, and English out-of-vocabulary G2P in a < 2.2M-parameter frontend.
- **Open licensing**: Apache-2.0 source code and trained weights under `v3/` and `v3_phase0/`, with CC-BY-4.0 attribution for the frozen `kyutai/mimi` training encoder.

## Architecture

`PrimeCALM-16k` (~31.7M total parameters in the `primary` configuration) separates text-to-phoneme conversion, autoregressive continuous latent generation, and causal streaming waveform decoding:

```text
Raw text (zh-TW + English)
  │
  ▼
┌─────────────────────────────────────────────────────────────────┐
│  prime-g2p-tw   (Apache-2.0, 2.04M params, FP32 / INT8 ONNX)    │
│  Text norm + PolyNet (1.60M) + OOVNet (0.45M) + CMUdict         │
└───────────────────────────────┬─────────────────────────────────┘
                                │ phone IDs (Bopomofo + ARPAbet)
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│  Acoustic Backbone + LSD Head   (Phase 2 — planned)             │
│  Causal AR transformer + monotonic pointer + 1–2 step LSD head  │
│  12.5 Hz continuous 32-d latent stream (80 ms / frame)          │
└───────────────────────────────┬─────────────────────────────────┘
                                │ 32-d continuous latents (12.5 Hz)
                                │ (target latents from frozen kyutai/mimi
                                │  512-d encoder -> 512->32 LinearVAE)
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│  PrimeDec-16k   (Apache-2.0, 3.46M params, stateful ONNX)       │
│  Causal streaming decoder (12 states) -> 16 kHz PCM waveform    │
└─────────────────────────────────────────────────────────────────┘
```

## Roadmap & Status

| Phase | Component | Status | Report |
|---|---|---|---|
| **Phase 0** | `PrimeCALM-16k` untrained speed skeleton & edge CPU benchmark | **PASS (GO)** | [`v3_phase0/PHASE0_BENCHMARK_REPORT.md`](v3_phase0/PHASE0_BENCHMARK_REPORT.md) |
| **Phase 1A** | `PrimeDec-16k` causal 16 kHz decoder (`kyutai/mimi` + `512→32` VAE) | **In Progress** (`base` done; `zhtw_v2` follow-up running) | [`v3/codec/PHASE1A_REPORT.md`](v3/codec/PHASE1A_REPORT.md) |
| **Phase 1B** | `prime-g2p-tw` bilingual `zh-TW` + English G2P frontend | **PASS** | [`v3/g2p/PHASE1B_REPORT.md`](v3/g2p/PHASE1B_REPORT.md) |
| **Phase 2** | `PrimeCALM-16k` acoustic model + LSD head training | **Planned** (pending Phase 1A `zhtw_v2` gate) | — |

---

## Verified Benchmarks & Metrics

### Phase 0 — End-to-End Speed Skeleton (`PrimeCALM-16k` `primary`, 31.7M params)

Untrained exact-shape streaming pipeline (`v3_phase0/runner.c` on ONNX Runtime C API, clause-chunked, 1 LSD step, worst case across short/medium/long bilingual utterances):

| Target Hardware | Metric | Target | Measured (`primary` FP32) | Verdict |
|---|---|---:|---:|---|
| Jetson Nano (4× A57) | RTF (2T / 4T) | ≤ 0.65 / ≤ 0.40 | **0.400** / **0.332** | **PASS** |
| Jetson Nano (4× A57) | TTFA (2T / 4T) | ≤ 250 ms | **130 ms** / **86 ms** | **PASS** |
| Amlogic S905X5 (4× A510) | 4 concurrent 1T streams | Real-time | **RTF 0.60–0.70**, 183 MB RSS | **PASS** |
| DGX Spark (Cortex-X925) | RTF (1T / 4T) | ≤ 0.20 / ≤ 0.08 | **0.059** / **0.040** | **PASS** |
| DGX Spark (Cortex-X925) | TTFA / Peak RSS | ≤ 80 ms / ≤ 180 MB | **18 ms** / **168 MB** | **PASS** |

Full protocol, INT8 results, and v2.1 comparisons: [`v3_phase0/PHASE0_BENCHMARK_REPORT.md`](v3_phase0/PHASE0_BENCHMARK_REPORT.md) and [`v3_phase0/README.md`](v3_phase0/README.md).

### Phase 1A — Causal Audio Decoder (`PrimeDec-16k`, 3.46M params)

Frozen `kyutai/mimi` 12.5 Hz encoder (CC-BY-4.0) + jointly trained Apache-2.0 `LinearVAEBottleneck` (`512 → 32`, 16.4K params) + stateful causal `PrimeDec-16k` (12 streaming states, 16 kHz output). Results below are for the `base` 300k-step run; a **`zhtw_v2` follow-up run is currently in progress** to tighten `eval_zhtw` ΔCER:

| Criterion | Target | Measured (`base`, 300k steps) | Verdict |
|---|---|---|---|
| Copy-synthesis ΔCER (`eval_en`, LibriTTS-R) | ≤ +0.015 | **+0.0027** (CER `0.0121` vs GT `0.0094`) | **PASS** |
| Copy-synthesis ΔCER (`eval_zhtw`, Common Voice) | ≤ +0.015 | **+0.0631** (`mimi_ref` ceiling `+0.0312` excl. 1 ASR outlier) | **In Progress (`zhtw_v2`)** |
| Speaker similarity (`eval_en` / `eval_zhtw`, WavLM) | ≥ 0.85 | **0.979** / **0.952** | **PASS** |
| Streaming parity (ONNX step 1/2/5 vs batch) | < 1e-5 | **2.11e-6** (`onnx_vs_torch`: `1.49e-6`) | **PASS** |
| Edge decode speed — Jetson Nano (2T / 4T) | Phase 0 budget | **7.29 ms** (RTF `0.091`) / **5.97 ms** (RTF `0.075`) per 80 ms frame | **PASS** |
| Edge decode speed — S905X5 (1T / 2T / 4T) | Phase 0 budget | **5.98 ms** / **5.33 ms** / **5.03 ms** per 80 ms frame | **PASS** |

Full copy-synthesis tables (CER, UTMOS, PESQ-wb, STOI) and diagnostic notes: [`v3/codec/PHASE1A_REPORT.md`](v3/codec/PHASE1A_REPORT.md).

### Phase 1B — Bilingual G2P Frontend (`prime-g2p-tw`, 2.04M params)

Pure `numpy` + `onnxruntime` frontend (`PolyNet` 1.60M + `OOVNet` 0.45M; **8.23 MB FP32 / 2.22 MB INT8**):

| Metric / Suite | `prime-g2p-tw` v2 (FP32) | `prime-g2p-tw` v2 (INT8) | v2.1 Baseline (`g2pw_int8+tw` / `g2p_en`) |
|---|---:|---:|---:|
| `tw_polyphones_300` (339 frozen targets) | **98.23%** (333/339) | **98.23%** (333/339) | 95.87% (325/339) |
| `tw_confirm_120` (126 hard contextual targets) | **92.86%** (117/126) | **92.86%** (117/126) | 98.41% (124/126) |
| CMUdict held-out OOV PER (6,389 words) | **10.00%** (7.64% no-stress) | **10.02%** (7.67% no-stress) | 10.67% (8.71% no-stress) |
| Jetson Nano latency (2T, short / med / long) | **9.44 / 19.11 / 40.47 ms** | 9.60 / 21.58 / 46.95 ms | > 200 ms (`g2pW`) |
| Amlogic S905X5 latency (2T, short / med / long) | 7.60 / 15.00 / **31.48 ms** | **7.20 / 14.81** / 31.77 ms | > 200 ms (`g2pW`) |

Full evaluation breakdown and edge latency tables: [`v3/g2p/PHASE1B_REPORT.md`](v3/g2p/PHASE1B_REPORT.md).

---

## Repository Structure

This branch (`v3`) is based on `custom-runtime` and adds all PrimeTTS v3 components under `v3/` and `v3_phase0/`, keeping legacy v2.1 files untouched:

```text
v3/                         # PrimeTTS v3 (Apache-2.0)
├── LICENSE                 # Apache License 2.0
├── NOTICE                  # Copyright & third-party attributions (incl. kyutai/mimi CC-BY-4.0)
├── THIRD_PARTY_NOTICES.md  # Pretrained model & evaluation tool notices
├── README.md               # v3 directory guide
├── codec/                  # Phase 1A: PrimeDec-16k, LinearVAEBottleneck, Mimi wrapper, train/eval/export
├── g2p/                    # Phase 1B: prime-g2p-tw frontend, data builders, training, tests, benchmarks
└── eval/                   # Frozen G2P evaluation sets (eval_v3_60, tw_polyphones_300, tw_confirm_120, eval_big)

v3_phase0/                  # Phase 0 untrained speed skeleton (Apache-2.0)
├── PHASE0_BENCHMARK_REPORT.md
├── runner.c                # C streaming benchmark runner (ONNX Runtime C API)
├── gen_models.py           # Exact-shape ONNX graph builder
└── results/                # Raw JSONL benchmark logs (Nano, S905X5, Spark)

# Legacy PrimeTTS v2.1 (POSL 1.0, inherited from custom-runtime)
runtime/, server/, demo/, tools/, tests/, docs/, LICENSE
```

## Quickstart

### Run `prime-g2p-tw` Unit Tests

Requires only Python 3 (stdlib) for the frontend text normalization, sandhi, and lexicon tests:

```bash
python3 -m unittest discover -s v3/g2p/tests -v
```

### Explore Scripts & Reports

- **Phase 0 speed skeleton**: see [`v3_phase0/README.md`](v3_phase0/README.md) to build the C runner (`runner.c`), generate exact-shape ONNX graphs (`gen_models.py`), and reproduce edge benchmarks.
- **Phase 1A codec (`PrimeDec-16k`)**: see [`v3/codec/primedec.py`](v3/codec/primedec.py), [`v3/codec/train.py`](v3/codec/train.py), [`v3/codec/export_onnx.py`](v3/codec/export_onnx.py), and [`v3/codec/PHASE1A_REPORT.md`](v3/codec/PHASE1A_REPORT.md).
- **Phase 1B G2P (`prime-g2p-tw`)**: see [`v3/g2p/frontend.py`](v3/g2p/frontend.py), [`v3/g2p/models.py`](v3/g2p/models.py), [`v3/g2p/DATA_PROVENANCE.md`](v3/g2p/DATA_PROVENANCE.md), and [`v3/g2p/PHASE1B_REPORT.md`](v3/g2p/PHASE1B_REPORT.md).

## Licensing & Attribution

- **PrimeTTS v3 (`v3/` and `v3_phase0/`)**: Licensed under the **Apache License, Version 2.0** — see [`v3/LICENSE`](v3/LICENSE).
- **Third-Party Attributions**: See [`v3/NOTICE`](v3/NOTICE), [`v3/THIRD_PARTY_NOTICES.md`](v3/THIRD_PARTY_NOTICES.md), and [`v3/g2p/THIRD_PARTY_NOTICES.md`](v3/g2p/THIRD_PARTY_NOTICES.md).
  - **`kyutai/mimi`** ([Hugging Face](https://huggingface.co/kyutai/mimi)): Licensed under **CC-BY-4.0** by Kyutai (Défossez et al., *Moshi: a speech-text foundation model for real-time dialogue*, 2024). Used strictly as a frozen 12.5 Hz training encoder and copy-synthesis reference ceiling.
  - **`prime-g2p-tw` bundled data**: CMU Pronouncing Dictionary (BSD-2-Clause), OpenCC character mappings (Apache-2.0), and Unicode Unihan readings (Unicode License v3).
- **Legacy PrimeTTS v2.1 files** (outside `v3/` and `v3_phase0/`, and on the `custom-runtime` branch): Governed by the **Prime Open-Source License (POSL) 1.0** — see [`LICENSE`](LICENSE).
