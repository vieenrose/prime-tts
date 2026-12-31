# PrimeTTS v3 (`PrimeCALM-16k`)

**PrimeTTS v3** is a lightweight, causal streaming Text-to-Speech (TTS) architecture with **zero-shot voice cloning** for bilingual **Taiwan Mandarin (`zh-TW`) + English** synthesis at **16 kHz**, designed to run in real time on edge ARM CPUs (**Jetson Nano**, **Amlogic S905X5**, and **DGX Spark**) and 100% client-side in WebAssembly, licensed under the **Prime Open-Source License (POSL) v1.0**.

- **Pretrained ONNX Bundle**: [huggingface.co/Luigi/PrimeTTS-v3](https://huggingface.co/Luigi/PrimeTTS-v3) (~52 MB INT8 core + optional 39.4 MB `voice_enc.int8.onnx`)
- **Live Browser Demo (WASM + Zero-Shot Voice Cloning)**: [huggingface.co/spaces/Luigi/PrimeTTS-v3-Streaming](https://huggingface.co/spaces/Luigi/PrimeTTS-v3-Streaming)

> Looking for PrimeTTS v2.1 (POSL v1.0)? It lives on the [`custom-runtime`](https://github.com/vieenrose/prime-tts/tree/custom-runtime) branch.

## Design Targets

- **Zero-shot voice cloning (`.pvoice`)**: clone any target speaker from **3–5 s of reference audio**, encoded once into a reusable `.pvoice` KV-cache speaker prefix (up to **62 frames @ 12.5 Hz**) and prepended to each clause with near-zero per-utterance overhead on edge CPUs.
- **16 kHz causal streaming** at a **12.5 Hz** latent frame rate (80 ms per frame) with low time-to-first-audio (TTFA) and < 180 MB peak RSS.
- **Edge CPU-first**: runs via ONNX Runtime (`numpy` + `onnxruntime` or C API) with no PyTorch, `transformers`, `g2pW`, or `espeak-ng` at inference time.
- **Bilingual `zh-TW` + English**: Taiwan-standard Bopomofo polyphone disambiguation, mixed-language text normalization, and English out-of-vocabulary G2P in a < 2.2M-parameter frontend.
- **Clear licensing**: Source code and trained weights under the **Prime Open-Source License (POSL) v1.0** (free for non-commercial, research, evaluation, educational, and commercial use below USD 1B annual revenue), with **CC-BY-4.0** attribution for the frozen `kyutai/mimi` training encoder.

## Architecture

`PrimeCALM-16k` (~31.7M total parameters in the `primary` configuration) separates text-to-phoneme conversion, autoregressive continuous latent generation, and causal streaming waveform decoding:

```mermaid
flowchart LR
    T(["Raw Text\n(zh-TW + English)"])
    V(["Reference Audio\n(3-5 s speaker prompt)"])

    subgraph FE["Phase 1B: prime-g2p-tw (2.04M, POSL v1.0)"]
        direction TB
        N["Text Normalization\n& Sandhi Rules"]
        P["PolyNet (1.60M)\nzh-TW Bopomofo"]
        O["OOVNet (0.45M)\n+ CMUdict ARPAbet"]
        N --> P
        N --> O
    end

    subgraph VC["Zero-Shot Voice Cloning"]
        direction TB
        PV["Enroll Once -> .pvoice\nKV-Cache Prefix (<= 62 frames)"]
    end

    subgraph AM["Phase 2: Acoustic Model (26.14M, POSL v1.0)"]
        direction TB
        AR["Causal AR Backbone\n+ Monotonic Pointer"]
        LSD["1-2 Step LSD Head\n12.5 Hz (32-d latent)"]
        AR --> LSD
    end

    subgraph DEC["Phase 1A: Causal Audio Codec (POSL v1.0)"]
        direction TB
        D["PrimeDec-16k (3.46M)\nStateful ONNX (12 states)"]
        M["Training Target:\nFrozen kyutai/mimi (CC-BY-4.0)\n512-d -> LinearVAE (32-d)"]
        M -. "train-time latents" .-> D
    end

    A(["16 kHz PCM Stream\n(80 ms / frame)"])

    T --> N
    V --> PV
    P --> AR
    O --> AR
    PV -->|"reusable KV prefix"| AR
    LSD -->|"32-d @ 12.5 Hz"| D
    D --> A

    classDef io fill:#1f2937,stroke:#60a5fa,color:#f9fafb,stroke-width:2px
    classDef g2p fill:#0f766e,stroke:#2dd4bf,color:#f0fdfa,stroke-width:1.5px
    classDef voice fill:#9d174d,stroke:#f472b6,color:#fdf2f8,stroke-width:1.5px
    classDef acoustic fill:#4338ca,stroke:#818cf8,color:#eef2ff,stroke-width:1.5px
    classDef codec fill:#b45309,stroke:#fbbf24,color:#fffbeb,stroke-width:1.5px
    classDef train fill:#374151,stroke:#9ca3af,color:#e5e7eb,stroke-dasharray: 5 5

    class T,V,A io
    class N,P,O g2p
    class PV voice
    class AR,LSD acoustic
    class D codec
    class M train
```

## Zero-Shot Voice Cloning (`.pvoice`)

PrimeTTS v3 supports zero-shot speaker adaptation without fine-tuning:

1. **One-time speaker enrollment**: A **3–5 s** reference clip is encoded with `kyutai/mimi` + the `512 → 32` `LinearVAEBottleneck` (up to **62 frames @ 12.5 Hz**) and prefilled through the acoustic backbone to produce a compact, reusable **`.pvoice` KV-cache speaker prefix**.
2. **Low-overhead edge synthesis**: At inference time on edge CPUs, the `.pvoice` prefix is simply prepended to the backbone's KV cache for each streamed clause — avoiding repeated reference encoding and keeping time-to-first-audio flat across long paragraphs.
3. **Speaker fidelity & status**: Verified end-to-end on unseen speakers in **Phase 2** (`PrimeCALM-16k` + `PrimeDec-16k` ONNX) with WavLM speaker similarity **0.930** (`eval_en`), **0.921** (`eval_aishell3` Mandarin), **0.847** (`eval_zhtw`), and **0.863** (bilingual `eval_v3_60`), alongside Phase 1A (`zhtw_v2`) copy-synthesis similarity of **0.978 / 0.976 / 0.959**.

## Roadmap & Status

| Phase | Component | Status | Report |
|---|---|---|---|
| **Phase 0** | `PrimeCALM-16k` untrained speed skeleton & edge CPU benchmark | **PASS (GO)** | [`v3_phase0/PHASE0_BENCHMARK_REPORT.md`](v3_phase0/PHASE0_BENCHMARK_REPORT.md) |
| **Phase 1A** | `PrimeDec-16k` causal 16 kHz decoder (`kyutai/mimi` + `512→32` VAE) | **PASS (`zhtw_v2`)** | [`v3/codec/PHASE1A_REPORT.md`](v3/codec/PHASE1A_REPORT.md) |
| **Phase 1B** | `prime-g2p-tw` bilingual `zh-TW` + English G2P frontend | **PASS** | [`v3/g2p/PHASE1B_REPORT.md`](v3/g2p/PHASE1B_REPORT.md) |
| **Phase 2** | `PrimeCALM-16k` acoustic model + LSD flow-map head (`26.14M`) | **PASS** | [`v3/acoustic/PHASE2_REPORT.md`](v3/acoustic/PHASE2_REPORT.md) |
| **Phase 3** | Production streaming runtime (Python + C11 + WASM web demo, `.pvoice`, CLI & HTTP `/v1/audio/speech`) | **PASS** | [`v3/runtime/PHASE3_REPORT.md`](v3/runtime/PHASE3_REPORT.md), [`v3/web-demo/DEMO_VERIFICATION.md`](v3/web-demo/DEMO_VERIFICATION.md) |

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

Frozen `kyutai/mimi` 12.5 Hz encoder (CC-BY-4.0) + jointly trained POSL v1.0 `LinearVAEBottleneck` (`512 → 32`, 16.4K params) + stateful causal `PrimeDec-16k` (12 streaming states, 16 kHz output). **`zhtw_v2`** (150k steps warm-started from `base`, 40/30/30 EN/AISHELL-3/CV-zhTW sampling, `KL = 0.01`) improves all three splits and passes clean English and clean studio Mandarin gates:

| Criterion | Target | `base` | **`zhtw_v2`** | Verdict (`zhtw_v2`) |
|---|---|---|---|---|
| Copy-synthesis ΔCER (`eval_en`, LibriTTS-R) | ≤ +0.015 | +0.0027 | **+0.0019** | **PASS** |
| Copy-synthesis ΔCER (`eval_aishell3`, studio Mandarin) | ≤ +0.015 | +0.0172 | **+0.0148** | **PASS** |
| Copy-synthesis ΔCER (`eval_zhtw`, noisy CV zh-TW) | ≤ +0.015 | +0.0631 | **+0.0572** (`mimi_ref` ceiling `+0.0312`) | Upstream Mimi / noise ceiling |
| Speaker similarity (`eval_en` / `eval_aishell3` / `eval_zhtw`) | ≥ 0.85 | 0.979 / 0.977 / 0.952 | **0.978 / 0.976 / 0.959** | **PASS** |
| Streaming parity (ONNX step 1/2/5 vs batch) | < 1e-5 | 2.11e-6 | **1.97e-6** (`onnx_vs_torch`: `3.45e-6`) | **PASS** |
| Edge decode speed — Jetson Nano (2T / 4T) | Phase 0 budget | 7.29 / 5.97 ms | **7.29 ms** (RTF `0.091`) / **5.97 ms** (RTF `0.075`) | **PASS** |
| Edge decode speed — S905X5 (1T / 2T / 4T) | Phase 0 budget | 5.98 / 5.33 / 5.03 ms | **5.98** / **5.33** / **5.03 ms** per 80 ms frame | **PASS** |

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

### Phase 2 — Acoustic Model & LSD Flow-Map Head (`PrimeCALM-16k`, 26.14M params)

End-to-end unseen-speaker ONNX TTS (`phone_enc.onnx` + `backbone[.int8].onnx` + `lsd.onnx` + `primedec_16k.onnx`) with zero-shot `.pvoice` prompts (`PV ≤ 62` frames). **100.0% EOS completion** across all 2,640 evaluated utterances and **zero quality loss** under INT8 dynamic quantization (**~52 MB** total end-to-end INT8 bundle: `2.22 MB` G2P + `35.87 MB` acoustic + `14 MB` `PrimeDec-16k`):

| Evaluation Split (Unseen Speakers) | CER (FP32 / INT8, 1–2 step LSD) | WavLM Spk Cos | UTMOS | EOS Rate |
|---|---:|---:|---:|---:|
| `eval_en` (200 LibriTTS-R `test.clean`, 37 spk) | **0.0129–0.0141** | **0.929–0.930** | **3.691–3.744** | **100.0%** |
| `eval_aishell3` (200 studio Mandarin, 41 spk) | **0.1141–0.1188** | **0.919–0.921** | **2.177–2.197** | **100.0%** |
| `eval_zhtw` (200 Common Voice zh-TW, 85 spk) | **0.1074–0.1150** | **0.839–0.847** | **2.618–2.654** | **100.0%** |
| `eval_v3_60` (60 bilingual zh-TW + EN + entities) | **0.0888–0.0942** | **0.855–0.863** | **3.063–3.102** | **100.0%** |

**Real-model S905X5 C runner INT8 streaming** (`v3_phase0/runner.c`, ONNX Runtime C API 1.20.1, `emit=1` 80 ms frame, clause-chunked, 10 s utterance):

| Config (Amlogic S905X5, 4× A510) | TTFA | RTF | Underrun | Peak RSS |
|---|---:|---:|---:|---:|
| **4T INT8 (1-step / 2-step LSD)** | **34.7 / 37.5 ms** | **0.1575 / 0.1862** (5.4–6.3× RT) | **0.0 ms** | **105.2 / 96.9 MB** |
| **2T INT8 (1-step / 2-step LSD)** | **43.0 / 42.8 ms** | **0.1727 / 0.1852** (5.4–5.8× RT) | **0.0 ms** | **101.9 / 95.7 MB** |
| **1T INT8 (1-step LSD)** | **58.3 ms** | **0.1900** (5.3× RT) | **0.0 ms** | **103.0 MB** |

Full training protocol, alignment design, FP32/INT8 tables, and streaming logs: [`v3/acoustic/PHASE2_REPORT.md`](v3/acoustic/PHASE2_REPORT.md).

### Phase 3 — Production Streaming Runtime (`v3/runtime/`, Python + C11)

> The C11 CER, UTMOS, speed and RSS figures were measured before the C11 runtime switched to `temp=0.45` with loudness normalization; see the note in [`v3/runtime/PHASE3_REPORT.md`](v3/runtime/PHASE3_REPORT.md).

PyTorch-free production inference stack (**52.04 MB** total INT8 ONNX bundle, **58–124 KB** binary `.pvoice` v1 speaker prefixes with CRC-32), clause-chunked 80 ms streaming, OpenAI-compatible HTTP server (`POST /v1/audio/speech`), and zero-Python C11 engine (`prime_tts_v3`) with full `prime-g2p-tw` parity:

- **Parity & Quality (`eval_v3_60`)**: **60/60** exact Python-vs-C G2P parity (`phone_ids`, `tone_ids`, `lang_ids`), **> 0.9999** FP32 waveform correlation, **100.0% EOS** across all 360 runs, and **0.0859 CER** (3.011 UTMOS) for production C INT8 1-step LSD.
- **Real Production C Benchmarks** (`prime_tts_v3`, real G2P + `.pvoice` + learned 3-way pointer/EOS, `medium` bilingual utterance):

| Target Hardware | Config (INT8, 1-Step LSD) | TTFA | RTF | Underrun | Peak RSS |
|---|---|---:|---:|---:|---:|
| **Amlogic S905X5** (4× A510) | 4T single stream | **33.9 ms** | **0.1544** (6.5× RT) | **0.0 ms** | **108.9 MB** |
| **Amlogic S905X5** (4× A510) | 4×1T concurrent streams | **84–116 ms** | **0.27–0.34** / stream (~13.7× agg.) | **0.0 ms** | **102–104 MB** / proc |
| **DGX Spark** (Grace CPU) | 4T single stream | **3.4 ms** | **0.0162** (61.7× RT) | **0.0 ms** | **102.9 MB** |

Full format spec, parity results, and runtime guide: [`v3/runtime/PHASE3_REPORT.md`](v3/runtime/PHASE3_REPORT.md), [`v3/runtime/README.md`](v3/runtime/README.md), [`v3/runtime/FORMAT.md`](v3/runtime/FORMAT.md), and [`v3/web-demo/DEMO_VERIFICATION.md`](v3/web-demo/DEMO_VERIFICATION.md) (recommended default `temp=0.45`, P0 streaming loudness stabilization & reference RMS preprocessing, and 10-speaker unseen EN + bilingual cloning verification).

---

## Repository Structure

```text
LICENSE                     # Prime Open-Source License (POSL) v1.0
NOTICE                      # Copyright & third-party attributions (incl. kyutai/mimi CC-BY-4.0)
README.md                   # Project overview, architecture, and benchmarks

v3/                         # PrimeTTS v3 source code, eval sets, and reports
├── LICENSE                 # Prime Open-Source License (POSL) v1.0
├── NOTICE                  # Third-party attributions
├── THIRD_PARTY_NOTICES.md  # Pretrained model & evaluation tool notices
├── README.md               # v3 directory guide
├── codec/                  # Phase 1A: PrimeDec-16k, LinearVAEBottleneck, Mimi wrapper, train/eval/export
├── g2p/                    # Phase 1B: prime-g2p-tw frontend, data builders, training, tests, benchmarks
├── acoustic/               # Phase 2: PrimeCALM-16k backbone + LSD head, CTC aligner, train/eval/export
├── runtime/                # Phase 3: PyTorch-free Python + C11 streaming runtime, .pvoice, CLI, HTTP server
├── web-demo/               # Static WASM/ORT-Web streaming TTS + in-browser zero-shot voice cloning demo
└── eval/                   # Frozen G2P evaluation sets (eval_v3_60, tw_polyphones_300, tw_confirm_120, eval_big)

v3_phase0/                  # Phase 0 untrained speed skeleton & edge benchmarks
├── PHASE0_BENCHMARK_REPORT.md
├── runner.c                # C streaming benchmark runner (ONNX Runtime C API)
├── gen_models.py           # Exact-shape ONNX graph builder
└── results/                # Raw JSONL benchmark logs (Nano, S905X5, Spark)
```

## Quickstart

### Run `prime-g2p-tw` Unit Tests

Requires only Python 3 (stdlib) for the frontend text normalization, sandhi, and lexicon tests:

```bash
python3 -m unittest discover -s v3/g2p/tests -v
```

### Production Streaming Runtime (`v3/runtime/`)

```bash
# 1. Enroll a 3-5 s speaker WAV into a .pvoice KV-cache prefix & pack a ~52 MB INT8 bundle
python3 v3/runtime/enroll_voice.py --wav ref.wav --codec-ckpt ema_final.pt --backbone backbone.onnx --out ./voices/speaker.pvoice
python3 v3/runtime/pack_bundle.py --out ./bundle --acoustic-dir ./onnx --codec-onnx primedec_16k.onnx --g2p-model-dir ./models_v2 --voices-dir ./voices --int8-only

# 2. Python CLI & OpenAI-compatible HTTP streaming server (zero PyTorch)
python3 v3/runtime/python/cli.py --bundle ./bundle --voice speaker --precision int8 --steps 1 --text "你好，歡迎使用 PrimeTTS v3。" --out out.wav
python3 v3/runtime/python/server.py --bundle ./bundle --host 0.0.0.0 --port 8080 --precision int8 --steps 1

# 3. C11 zero-Python streaming engine (ONNX Runtime C API)
make -C v3/runtime/c ORT_DIR=/path/to/onnxruntime
./v3/runtime/c/prime_tts_v3 --bundle ./bundle --voice speaker --int8 --steps 1 --threads 4 --text "Hello from PrimeTTS v3!" --out out.wav
```

### Explore Scripts & Reports

- **Phase 0 speed skeleton**: see [`v3_phase0/README.md`](v3_phase0/README.md) to build the C runner (`runner.c`), generate exact-shape ONNX graphs (`gen_models.py`), and reproduce edge benchmarks.
- **Phase 1A codec (`PrimeDec-16k`)**: see [`v3/codec/primedec.py`](v3/codec/primedec.py), [`v3/codec/train.py`](v3/codec/train.py), [`v3/codec/export_onnx.py`](v3/codec/export_onnx.py), and [`v3/codec/PHASE1A_REPORT.md`](v3/codec/PHASE1A_REPORT.md).
- **Phase 1B G2P (`prime-g2p-tw`)**: see [`v3/g2p/frontend.py`](v3/g2p/frontend.py), [`v3/g2p/models.py`](v3/g2p/models.py), [`v3/g2p/DATA_PROVENANCE.md`](v3/g2p/DATA_PROVENANCE.md), and [`v3/g2p/PHASE1B_REPORT.md`](v3/g2p/PHASE1B_REPORT.md).
- **Phase 2 acoustic model (`PrimeCALM-16k`)**: see [`v3/acoustic/model.py`](v3/acoustic/model.py), [`v3/acoustic/train.py`](v3/acoustic/train.py), [`v3/acoustic/export_onnx.py`](v3/acoustic/export_onnx.py), [`v3/acoustic/infer.py`](v3/acoustic/infer.py), and [`v3/acoustic/PHASE2_REPORT.md`](v3/acoustic/PHASE2_REPORT.md).
- **Phase 3 production runtime**: see [`v3/runtime/README.md`](v3/runtime/README.md), [`v3/runtime/FORMAT.md`](v3/runtime/FORMAT.md), and [`v3/runtime/PHASE3_REPORT.md`](v3/runtime/PHASE3_REPORT.md).

## Licensing & Attribution

- **PrimeTTS v3**: Licensed under the **Prime Open-Source License (POSL) v1.0** (`LicenseRef-Prime-Open-Source-1.0`) — see [`LICENSE`](LICENSE) (and [`v3/LICENSE`](v3/LICENSE)).
- **Third-Party Attributions**: See [`NOTICE`](NOTICE), [`v3/THIRD_PARTY_NOTICES.md`](v3/THIRD_PARTY_NOTICES.md), and [`v3/g2p/THIRD_PARTY_NOTICES.md`](v3/g2p/THIRD_PARTY_NOTICES.md).
  - **`kyutai/mimi`** ([Hugging Face](https://huggingface.co/kyutai/mimi)): Licensed under **CC-BY-4.0** by Kyutai (Défossez et al., *Moshi: a speech-text foundation model for real-time dialogue*, 2024). Used strictly as a frozen 12.5 Hz training encoder and copy-synthesis reference ceiling.
  - **`prime-g2p-tw` bundled data**: CMU Pronouncing Dictionary (BSD-2-Clause), OpenCC character mappings (Apache-2.0), and Unicode Unihan readings (Unicode License v3).
- PrimeTTS v2.1 lives on the [`custom-runtime`](https://github.com/vieenrose/prime-tts/tree/custom-runtime) branch under POSL v1.0.
