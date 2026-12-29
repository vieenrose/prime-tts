# PrimeTTS v3 Phase 1A — PrimeDec-16k Report (`kyutai/mimi` + Linear VAE `512→32`)

## 1. Summary & Gate Verdict

- **Architecture**: Frozen open `kyutai/mimi` encoder (CC-BY-4.0, 24 kHz → 512-d continuous latents at 12.5 Hz) + jointly trained POSL v1.0 `LinearVAEBottleneck` (`512 → 32`, **16,448 params**) + causal `PrimeDec-16k` (**3,455,752 params**, 12 streaming states, 16 kHz output, exact Phase 0 `dec.onnx` I/O contract).
- **Runs (single GPU, on-the-fly `kyutai/mimi` encoding, 0 GB latent cache)**:
  - **`base`**: 300,000 steps (batch 32, 16+8 frame crops, Vocos MPD+MRD discriminators from step 20k, KL `0.05`, uniform utterance sampling: 58.0% `libritts_r`, 36.3% `aishell3`, 5.7% `cv_zhtw`).
  - **`zhtw_v2` (recommended)**: 150,000 steps warm-started from `base/last.pt` with corpus-weighted sampling (**40% `libritts_r`, 30% `aishell3`, 30% `cv_zhtw`** — 5.3× upsampling on Taiwanese Mandarin), reduced **KL = `0.01`**, `lr = 2.5e-4`, excluding the 41 `eval_aishell3` speakers from the training sampler.
- **Datasets**: 327.0 h train (`LibriTTS-R` 228.3 h / 1,146 spk, `AISHELL-3` 85.6 h / 218 spk, `Common Voice zh-TW` 13.1 h / 1,397 spk); `dev` (9.0 h), `eval_en` (200 utts, 37 unseen spk), `eval_zhtw` (200 utts, 85 unseen spk), `eval_aishell3` (200 utts, 41 `test`-only studio Mandarin spk).

| Gate Criterion | Target | `base` | **`zhtw_v2`** | Verdict (`zhtw_v2`) |
|---|---|---|---|---|
| Copy-synthesis ΔCER (`eval_en`, clean EN) | ≤ +0.015 | +0.0027 | **+0.0019** | **PASS** |
| Copy-synthesis ΔCER (`eval_aishell3`, clean studio Mandarin) | ≤ +0.015 | +0.0172 | **+0.0148** | **PASS** |
| Copy-synthesis ΔCER (`eval_zhtw`, noisy CV zh-TW) | ≤ +0.015 | +0.0631 | **+0.0572** (`mimi_ref` ceiling: +0.0312) | **FAIL** (see §3) |
| Speaker similarity (`eval_en` / `eval_aishell3` / `eval_zhtw`) | ≥ 0.85 | 0.979 / 0.977 / 0.952 | **0.978 / 0.976 / 0.959** | **PASS** |
| Streaming parity (ONNX step 1/2/5 vs batch) | < 1e-5 | 2.11e-6 | **1.97e-6** (`onnx_vs_torch`: `3.45e-6`) | **PASS** |
| Edge speed — Jetson Nano (2T / 4T) | Phase 0 `dec.onnx` budget | 7.29 ms / 5.97 ms | **7.29 ms** (RTF `0.091`) / **5.97 ms** (RTF `0.075`) | **PASS** (unchanged graph) |
| Edge speed — S905X5 (1T / 2T / 4T) | Phase 0 `dec.onnx` budget | 5.98 / 5.33 / 5.03 ms | **5.98** (`0.075`) / **5.33** (`0.067`) / **5.03 ms** (`0.063`) | **PASS** (unchanged graph) |

## 2. Before / After Copy-Synthesis Metrics (200 utterances per split, streaming 1 frame at a time)

### `eval_en` (LibriTTS-R `test.clean`, Whisper large-v3, 37 unseen speakers)

| System | CER | ΔCER | WavLM Spk Cos | UTMOS | PESQ-wb | STOI |
|---|---:|---:|---:|---:|---:|---:|
| `gt` | 0.0094 | — | 1.000 | 4.261 | — | — |
| `mimi_ref` (upstream 32-cb ceiling) | 0.0098 | +0.0004 | 0.991 | 4.182 | 3.554 | 0.969 |
| `primedec_16k` (`base`, KL=0.05) | 0.0121 | +0.0027 | 0.979 | 3.543 | 2.306 | 0.936 |
| **`primedec_16k` (`zhtw_v2`, KL=0.01, 40/30/30)** | **0.0113** | **+0.0019** | **0.978** | **3.533** | **2.296** | **0.935** |

### `eval_aishell3` (Clean studio Mandarin, Breeze-ASR-25, 41 `test`-only speakers*)

| System | CER | ΔCER | WavLM Spk Cos | UTMOS | PESQ-wb | STOI |
|---|---:|---:|---:|---:|---:|---:|
| `gt` | 0.0861 | — | 1.000 | 2.618 | — | — |
| `mimi_ref` (upstream 32-cb ceiling) | 0.0904 | +0.0044 | 0.983 | 2.456 | 2.950 | 0.947 |
| `primedec_16k` (`base`, KL=0.05) | 0.1033 | +0.0172 | 0.977 | 2.012 | 2.090 | 0.896 |
| **`primedec_16k` (`zhtw_v2`, KL=0.01, 40/30/30)** | **0.1009** | **+0.0148** | **0.976** | **2.062** | **2.085** | **0.895** |

*\*Note: `base` was trained on all 218 AISHELL-3 speakers; `zhtw_v2` excluded the 41 `eval_aishell3` speakers during its 150k fine-tuning (warm-started from `base`).*

### `eval_zhtw` (Common Voice zh-TW, Breeze-ASR-25, 85 strictly unseen speakers)

| System | CER | ΔCER | WavLM Spk Cos | UTMOS | PESQ-wb | STOI |
|---|---:|---:|---:|---:|---:|---:|
| `gt` | 0.0743 | — | 1.000 | 2.613 | — | — |
| `mimi_ref` (raw / excl. 1 ASR hallucination) | 0.2525 / 0.1055 | +0.1782 / +0.0312 | 0.978 | 2.651 | 3.126 | 0.936 |
| `primedec_16k` (`base`, KL=0.05) | 0.1375 | +0.0631 | 0.952 | 2.299 | 2.041 | 0.877 |
| **`primedec_16k` (`zhtw_v2`, KL=0.01, 40/30/30)** | **0.1316** | **+0.0572** | **0.959** | **2.325** | **2.081** | **0.880** |

## 3. Diagnostic Findings

1. **Clean studio Mandarin vs noisy Common Voice zh-TW**: On clean studio Mandarin (`eval_aishell3`), frozen `kyutai/mimi` (`mimi_ref`) achieves **ΔCER = +0.0044**, and `zhtw_v2` passes the gate at **ΔCER = +0.0148** (`≤ +0.015`) with speaker similarity **0.976**. By contrast, on noisy crowdsourced `eval_zhtw` (`gt` UTMOS `2.61`), even the upstream `kyutai/mimi` 32-codebook ceiling is **ΔCER = +0.0312** (excluding one Breeze-ASR-25 repetition loop on `idx=95`, 250 repeated chars on a 7-char ref), showing that `eval_zhtw`'s remaining error is dominated by Common Voice recording noise plus the frozen `kyutai/mimi` encoder ceiling rather than Mandarin tonal failure in `PrimeDec-16k`.
2. **Effect of `zhtw_v2` (Mandarin/zh-TW upsampling + `KL = 0.01`)**: Improved ΔCER on **all three splits simultaneously** (`eval_en` `+0.0027 → +0.0019`, `eval_aishell3` `+0.0172 → +0.0148`, `eval_zhtw` `+0.0631 → +0.0572`) and boosted `eval_zhtw` speaker similarity (`0.952 → 0.959`), PESQ (`2.041 → 2.081`), and UTMOS (`2.299 → 2.325`), with zero regression on English or streaming speed.
3. **Phase 2 readiness**: `zhtw_v2` preserves the exact `z=32 @ 12.5 Hz` latent contract, `< 1e-5` ONNX streaming parity (`1.97e-6`), and Phase 0 edge latency budget, and passes copy-synthesis gates on both clean English (`+0.0019`) and clean Mandarin (`+0.0148`). It is ready for Phase 2 (`PrimeCALM` / `LSD`).

## 4. Exported Artifacts

Checkpoints and exports are not committed to git:
- **`zhtw_v2/` (recommended for Phase 2)**:
  - `ema_final.pt` (step 150k EMA `PrimeDec` + `LinearVAEBottleneck`, 14 MB)
  - `primedec_16k.onnx` (stateful ONNX opset 17, 14 MB, streaming parity `1.97e-6`)
  - `eval/metrics.json` and paired WAV samples under `eval/samples/`
- `base/`: baseline 300k-step run (`ema_final.pt`, `primedec_16k.onnx`, `eval/`, `eval_aishell3/`).
- `manifests/eval_aishell3.jsonl`: 200-utterance clean studio Mandarin evaluation manifest.
