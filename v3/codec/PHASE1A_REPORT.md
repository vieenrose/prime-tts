# PrimeTTS v3 Phase 1A — PrimeDec-16k Report (`kyutai/mimi` + Linear VAE `512→32`)

## 1. Summary & Gate Verdict

- **Architecture**: Frozen open `kyutai/mimi` encoder (CC-BY-4.0, 24 kHz → 512-d continuous latents at 12.5 Hz) + jointly trained Apache-2.0 `LinearVAEBottleneck` (`512 → 32`, **16,448 params**) + causal `PrimeDec-16k` (**3,455,752 params**, 12 streaming states, 16 kHz output, exact Phase 0 `dec.onnx` I/O contract).
- **Training**: 300,000 steps (batch 32, 16+8 frame crops, Vocos MPD+MRD discriminators from step 20k, KL warmup `0 → 0.05` over 10k steps, bf16, EMA) on a single GPU using on-the-fly `kyutai/mimi` encoding (0 GB latent cache).
- **Datasets**: 327.0 h train (`LibriTTS-R` 228.3 h / 1,146 spk, `AISHELL-3` 85.6 h / 218 spk, `Common Voice zh-TW` 13.1 h / 1,397 spk); speaker-disjoint `dev` (9.0 h), `eval_en` (200 utts, 37 spk), `eval_zhtw` (200 utts, 85 spk).

| Gate Criterion | Target | Measured | Verdict |
|---|---|---|---|
| Copy-synthesis ΔCER (`eval_en`) | ≤ +0.015 | **+0.0027** (CER `0.0121` vs GT `0.0094`) | **PASS** |
| Copy-synthesis ΔCER (`eval_zhtw`) | ≤ +0.015 | **+0.0631** (CER `0.1375` vs GT `0.0743`; `mimi_ref` ceiling is **+0.0312** excl. 1 ASR hallucination) | **FAIL** (see §3) |
| Speaker similarity (`eval_en` / `eval_zhtw`) | ≥ 0.85 | **0.979** / **0.952** (WavLM cosine vs GT) | **PASS** |
| Streaming parity (ONNX step 1/2/5 vs batch) | < 1e-5 | **2.11e-6** (`onnx_vs_torch`: `1.49e-6`) | **PASS** |
| Edge speed — Jetson Nano (2T / 4T) | Phase 0 `dec.onnx` budget | **7.29 ms** (RTF `0.091`) / **5.97 ms** (RTF `0.075`) per 80 ms frame | **PASS** |
| Edge speed — S905X5 (1T / 2T / 4T) | Phase 0 `dec.onnx` budget | **5.98 ms** (`0.075`) / **5.33 ms** (`0.067`) / **5.03 ms** (`0.063`) per 80 ms frame | **PASS** |

## 2. Full Copy-Synthesis Metrics (200 utterances per split, streaming 1 frame at a time)

### `eval_en` (LibriTTS-R `test.clean`, Whisper large-v3)

| System | CER | ΔCER | WavLM Spk Cos | UTMOS | PESQ-wb | STOI |
|---|---:|---:|---:|---:|---:|---:|
| `gt` | 0.0094 | — | 1.000 | 4.261 | — | — |
| `mimi_ref` (upstream 32-cb ceiling) | 0.0098 | +0.0004 | 0.991 | 4.182 | 3.554 | 0.969 |
| **`primedec_16k` (512→32 VAE + causal dec)** | **0.0121** | **+0.0027** | **0.979** | **3.543** | **2.306** | **0.936** |

### `eval_zhtw` (Common Voice zh-TW held-out speakers, Breeze-ASR-25)

| System | CER | ΔCER | WavLM Spk Cos | UTMOS | PESQ-wb | STOI |
|---|---:|---:|---:|---:|---:|---:|
| `gt` | 0.0743 | — | 1.000 | 2.613 | — | — |
| `mimi_ref` (raw / excl. 1 ASR hallucination) | 0.2525 / 0.1055 | +0.1782 / +0.0312 | 0.978 | 2.651 | 3.126 | 0.936 |
| **`primedec_16k` (512→32 VAE + causal dec)** | **0.1375** | **+0.0631** | **0.952** | **2.299** | **2.041** | **0.877** |

## 3. Diagnostic Note on `eval_zhtw` ΔCER

1. **Frozen `kyutai/mimi` ceiling**: On `eval_zhtw`, `mimi_ref` triggered a single Breeze-ASR-25 repetition loop (`idx=95`, 250 repeated chars on a 7-char ref). Even after removing that outlier, the upstream `kyutai/mimi` 32-codebook reference itself has `CER = 0.1055` (**ΔCER = +0.0312**), already 2× above the `+0.015` threshold, reflecting Mimi's English-dominant pretraining and Common Voice zh-TW's lower recording quality (`gt` UTMOS `2.61` vs `4.26` on LibriTTS-R).
2. **Bottleneck + decoder gap**: On clean English (`eval_en`), the gap between `primedec_16k` and `mimi_ref` is only **+0.0023 CER**; on noisy `eval_zhtw` (which represents only 5.5% of training utterances), the gap to `mimi_ref` is **+0.0319 CER**.
3. **Follow-up options if zh-TW ΔCER must be tightened before Phase 2**:
   - Upsample `cv_zhtw` + `aishell3` in the training sampler and/or test the `wide` (4.68M) decoder variant or lower KL weight (`0.01`).
   - Evaluate on clean studio Mandarin (held-out `AISHELL-3` speakers) to separate Common Voice microphone noise from Mandarin tonal intelligibility.
   - If the frozen `kyutai/mimi` `+0.0312` ceiling itself is unacceptable for zh-TW, a multilingual encoder or fine-tuning Mimi's upper encoder layers on zh-TW/Mandarin would be required.

## 4. Exported Artifacts

- Checkpoints & exports (not committed to git):
  - `ema_final.pt` (step 300k EMA `PrimeDec` + `LinearVAEBottleneck`, 14 MB)
  - `primedec_16k.onnx` (stateful ONNX opset 17, 14 MB, parity `2.11e-6`)
  - `eval/metrics.json` and 14 paired WAVs under `eval/samples/`
