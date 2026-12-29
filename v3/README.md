# PrimeTTS v3 (`PrimeCALM-16k`)

PrimeTTS v3 is an **Apache-2.0** causal streaming Text-to-Speech architecture targeting **16 kHz** real-time bilingual (Taiwan Mandarin `zh-TW` + English) synthesis on edge ARM CPUs (Jetson Nano, Amlogic S905X5, and DGX Spark).

> **Licensing**: All PrimeTTS v3 code and documentation under `v3/` and `v3_phase0/` are licensed under the **Apache License, Version 2.0** ([`v3/LICENSE`](LICENSE)). Third-party attributions — including **CC-BY-4.0** attribution for `kyutai/mimi` encoder weights — are documented in [`v3/NOTICE`](NOTICE) and [`v3/THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). PrimeTTS v2.1 on `custom-runtime` remains under POSL 1.0.

## Architecture Overview

PrimeTTS v3 (`PrimeCALM-16k`, ~31.7M total parameters in `primary`) is designed for low-latency causal streaming on CPU via ONNX Runtime:

1. **Bilingual Frontend (`prime-g2p-tw`, 2.04M params)** — Pure `numpy` + `onnxruntime` Taiwan Mandarin + English text normalization and G2P:
   - `PolyNet` (1.60M params): contextual Taiwan polyphone disambiguator outputting Bopomofo.
   - `OOVNet` (0.45M params): English out-of-vocabulary seq2seq G2P (backed by CMUdict).
   - Removes the v2.1 BERT-based `g2pW` bottleneck (>200 ms) down to **6.4–9.4 ms** (short) / **11.4–19.1 ms** (medium) on edge boards.
2. **Acoustic Backbone + LSD Head (Phase 2, planned)** — Causal autoregressive phone-to-latent transformer with monotonic pointer alignment and a 1–2 step Latent Consistency / Flow-Matching (LSD) head operating at **12.5 Hz** (80 ms frames) in a 32-dimensional continuous latent space.
3. **Causal Streaming Audio Decoder (`PrimeDec-16k`, 3.46M params)** — Stateful streaming decoder (12 streaming states, 80 ms frame step → 1,280 samples @ 16 kHz) trained against a frozen open `kyutai/mimi` encoder (CC-BY-4.0) through a jointly trained Apache-2.0 `LinearVAEBottleneck` (`512 → 32`, 16.4K params).

## Roadmap & Phase Status

| Phase | Component | Status | Key Results | Report |
|---|---|---|---|---|
| **Phase 0** | `PrimeCALM-16k` speed skeleton & edge benchmark | **GO (PASS)** | Jetson Nano: RTF **0.400** (2T) / **0.332** (4T), TTFA **130 ms** (2T) / **86 ms** (4T). Spark: RTF **0.059** (1T) / **0.040** (4T), TTFA **18 ms**, RSS **168 MB**. S905X5: 4 concurrent 1T streams at RTF **0.60–0.70**. | [`v3_phase0/PHASE0_BENCHMARK_REPORT.md`](../v3_phase0/PHASE0_BENCHMARK_REPORT.md) |
| **Phase 1A** | `PrimeDec-16k` causal 16 kHz decoder (`kyutai/mimi` + `512→32` VAE) | **In Progress (`zhtw_v2` follow-up)** | `base` (300k steps): `eval_en` ΔCER **+0.0027** (PASS), Spk Sim **0.979 / 0.952** (PASS), streaming parity **2.11e-6** (PASS), edge decode **5.0–7.3 ms / 80 ms frame** (PASS). `eval_zhtw` ΔCER **+0.0631** (FAIL vs `+0.015` gate; `zhtw_v2` follow-up training is currently in progress to close the zh-TW gap). | [`v3/codec/PHASE1A_REPORT.md`](codec/PHASE1A_REPORT.md) |
| **Phase 1B** | `prime-g2p-tw` bilingual G2P frontend | **PASS** | **98.23%** on frozen `tw_polyphones_300` (333/339, FP32 & INT8 identical; +2.36 pp vs v2.1 `g2pw_int8+tw_overrides`), **92.86%** on `tw_confirm_120`, **10.00%** CMUdict held-out PER, **2.04M** params (**2.22 MB** INT8), **<10 ms** short-utterance latency on Nano & S905X5. | [`v3/g2p/PHASE1B_REPORT.md`](g2p/PHASE1B_REPORT.md) |
| **Phase 2** | `PrimeCALM-16k` acoustic model + LSD head training | Planned | Pending Phase 1A `zhtw_v2` gate sign-off. | — |

## Directory Structure

```text
v3_phase0/          # Phase 0 untrained speed skeleton (C ORT runner, ONNX builder, benchmarks)
v3/
├── LICENSE         # Apache License 2.0
├── NOTICE          # Copyright & third-party attributions (including kyutai/mimi CC-BY-4.0)
├── THIRD_PARTY_NOTICES.md
├── README.md       # This file
├── codec/          # Phase 1A: PrimeDec-16k, LinearVAEBottleneck, Mimi wrapper, training & eval
├── g2p/            # Phase 1B: prime-g2p-tw frontend, data builders, training, tests, benchmarks
└── eval/           # Frozen evaluation sets (eval_v3_60, tw_polyphones_300, tw_confirm_120, eval_big)
```

## Quick Verification

Run the `prime-g2p-tw` unit test suite (requires only Python stdlib + `numpy` for runtime frontend tests):

```bash
python3 -m unittest discover -s v3/g2p/tests
```
