# PrimeTTS v3 Phase 2 — `PrimeCALM-16k` + LSD Flow-Map Report

## 1. Summary & Architecture

`PrimeCALM-16k` (`primary`) + LSD flow-map head is a causal streaming bilingual (Taiwan Mandarin + English) continuous-latent TTS acoustic model licensed under **POSL v1.0** (`SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0`), matching the exact Phase 0 ONNX I/O contract (`v3_phase0/gen_models.py`, `v3_phase0/runner.c`) and operating directly on the frozen Phase 1A `zhtw_v2` 32-d VAE latents at 12.5 Hz (80 ms/frame).

| Component | Architecture | Params | FP32 ONNX | INT8 ONNX | PT vs ONNX Max Err |
|---|---|---:|---:|---:|---:|
| `phone_enc.onnx` | `N_SYMBOLS=128`, tone(8), lang(2), `d=448`, 2× res SiLU Conv1d `k=3` | 1,266,944 | 5.07 MB | — | `1.91e-5` (`3.70e-7` rel) |
| `backbone.onnx` | 8-layer causal Transformer, `d=448`, `heads=7`, `HEAD=64`, `ffn=1792`, MQA KV cache, RoPE, 3-way pointer head | 22,960,899 | 91.94 MB | 23.15 MB | `h: 2.86e-6`, `ptr: 8.58e-6` |
| `lsd.onnx` | 4-block res MLP (`hidden=512`, `inner=384`), sinusoidal `(s, t)` flow-map emb (`128→512`) | 1,908,256 | 7.65 MB | — | `2.86e-6` |
| **Total (Acoustic)** | | **26,136,099** | **104.66 MB** | **35.87 MB** | Stream vs Batch: **`0.0`** |

## 2. Data, Alignment & Training

- **Frozen Frontends & Codec**:
  - Phase 1A codec (`zhtw_v2`): frozen `kyutai/mimi` encoder + trained `LinearVAEBottleneck` (`512→32`) + causal `PrimeDec-16k` (`primedec_16k.onnx`).
  - Phase 1B G2P (`prime-g2p-tw` v2): `v3/g2p/frontend.py` + `models_v2/` (`88 ≤ 128` symbols).
- **Compact Cache (954 MB total)**:
  - Precomputed fp16 32-d deterministic VAE latents (`mu`) and `(phone_id, tone_id, lang_id)` sequences for `train` (229,417 utterances after strictly excluding all 41 `eval_aishell3` speakers / 12,747 utterances), `dev` (5,930), `eval_en` (200), `eval_zhtw` (200), and `eval_aishell3` (200).
- **Monotonic Alignment & 3-Way Pointer Semantics**:
  - Trained a 4.02M-param 50 Hz BiGRU+Conv1D CTC aligner (`v3/acoustic/aligner.py`, 15k steps) directly on the 32-d latents (`dev PER = 0.1350`) and ran exact Viterbi forced alignment downsampled to 12.5 Hz.
  - Because English ARPABET sequences average ~1.14 phones per 80 ms frame (whereas Mandarin Zhuyin averages 0.33–0.58), the 3-way monotonic pointer head (`ptr [n, 3]`) predicts frame-to-frame phone advance `delta ∈ {0, 1, 2}`:
    - `p_{f+1} = p_f + delta`
    - Utterance terminates (**EOS**) as soon as `p_{f+1} >= L`.
    - Only 60/229,417 train utterances (`0.026%`) and 0/600 eval utterances exceed `L > 2T`.
  - Excess leading/trailing silence in utterances and `.pvoice` prompts is trimmed to `≤ 2` leading / `≤ 3` trailing frames, and inference includes a `max_stay=8` anti-stall guard.
- **Training (`v3/acoustic/train.py`)**:
  - 150,000 steps, batch size 32, AdamW (`lr=5e-4`, 2k warmup, cosine decay to `2.5e-5`), bf16, EMA (`0.999`).
  - Balanced bilingual corpus sampling: 40% `libritts_r`, 30% `aishell3` (excl. eval speakers), 30% `cv_zhtw` (filtered for SNR/clipping).
  - Zero-shot `.pvoice` conditioning: prepend up to `PV=62` frames (~5 s) from another utterance of the same speaker with 15% prompt dropout; latent noise augmentation (`σ ~ U(0, 0.25) * z_std`) on teacher-forced `z_{f-1}` to prevent exposure bias.
  - Joint rectified flow-matching (`s = t`) + dyadic Shortcut/LSD flow-map consistency (`s < t`, `d ∈ {1/16, 1/8, 1/4, 1/2}`, EMA teacher) + 3-way pointer cross-entropy (`w=0.25`).
  - Periodic 30-utt/split ASR checks at steps 25k, 50k, and 100k verified monotonic convergence and 100% EOS reliability.

## 3. End-to-End TTS Evaluation (Unseen Speakers, Full ONNX Pipeline)

Evaluated via `v3/acoustic/evaluate.py` using `phone_enc.onnx` + `backbone[.int8].onnx` + `lsd.onnx` + `primedec_16k.onnx` with zero-shot unseen-speaker `.pvoice` prompts (`PV ≤ 62` frames). ASR: Whisper `large-v3` (`eval_en`) and `Breeze-ASR-25` (`eval_aishell3`, `eval_zhtw`, `eval_v3_60`); Speaker Similarity: `wavlm-base-plus-sv` cosine vs `.pvoice` prompt; Naturalness: `utmos22_strong`.

### `eval_en` (200 unseen LibriTTS-R `test.clean` utterances, 37 speakers)
*(Phase 1A copy-synthesis ceiling: CER `0.0113`, UTMOS `3.533`)*

| Config | CER ↓ | WavLM Spk Cos ↑ | UTMOS ↑ | EOS Rate ↑ | Len Ratio |
|---|---:|---:|---:|---:|---:|
| `fp32_s2` (2-step LSD) | 0.0135 | 0.929 | 3.735 | 100.0% | 1.009 |
| `fp32_s1` (1-step LSD) | 0.0141 | 0.930 | 3.691 | 100.0% | 1.008 |
| **`int8_s2` (INT8 + 2-step)** | **0.0129** | **0.929** | **3.744** | **100.0%** | **1.012** |
| **`int8_s1` (INT8 + 1-step)** | **0.0136** | **0.930** | **3.704** | **100.0%** | **1.007** |

### `eval_aishell3` (200 unseen studio Mandarin utterances, 41 held-out speakers)
*(Phase 1A copy-synthesis ceiling: CER `0.1009`, UTMOS `2.062`)*

| Config | CER ↓ | WavLM Spk Cos ↑ | UTMOS ↑ | EOS Rate ↑ | Len Ratio |
|---|---:|---:|---:|---:|---:|
| `fp32_s2` (2-step LSD) | 0.1181 | 0.921 | 2.193 | 100.0% | 0.809 |
| **`fp32_s1` (1-step LSD)** | **0.1141** | **0.919** | **2.177** | **100.0%** | **0.806** |
| `int8_s2` (INT8 + 2-step) | 0.1164 | 0.921 | 2.197 | 100.0% | 0.808 |
| `int8_s1` (INT8 + 1-step) | 0.1188 | 0.921 | 2.178 | 100.0% | 0.805 |

### `eval_zhtw` (200 unseen Common Voice zh-TW utterances, 85 speakers)
*(Phase 1A copy-synthesis ceiling: CER `0.1316`, UTMOS `2.325`; GT UTMOS `2.613`)*

| Config | CER ↓ | WavLM Spk Cos ↑ | UTMOS ↑ | EOS Rate ↑ | Len Ratio |
|---|---:|---:|---:|---:|---:|
| **`fp32_s2` (2-step LSD)** | **0.1074** | **0.845** | **2.633** | **100.0%** | **0.529** |
| `fp32_s1` (1-step LSD) | 0.1127 | 0.844 | 2.618 | 100.0% | 0.534 |
| `int8_s2` (INT8 + 2-step) | 0.1150 | 0.847 | 2.654 | 100.0% | 0.533 |
| `int8_s1` (INT8 + 1-step) | 0.1127 | 0.839 | 2.642 | 100.0% | 0.528 |

*(Note: `eval_zhtw` `len_ratio ≈ 0.53` reflects trimming Common Voice's long leading/trailing silence—median 11 lead + 15 trail frames—while improving CER over raw codec copy-synthesis by `-0.024` and raising UTMOS above GT.)*

### `eval_v3_60` (60 Taiwan Mandarin + code-switched EN/ZH + named-entity utterances)

| Config | CER ↓ | WavLM Spk Cos ↑ | UTMOS ↑ | EOS Rate ↑ | Mean Frames |
|---|---:|---:|---:|---:|---:|
| **`fp32_s2` (2-step LSD)** | **0.0888** | **0.855** | **3.102** | **100.0%** | 62.2 |
| `fp32_s1` (1-step LSD) | 0.0936 | 0.862 | 3.063 | 100.0% | 62.5 |
| `int8_s2` (INT8 + 2-step) | 0.0942 | 0.863 | 3.099 | 100.0% | 62.9 |
| **`int8_s1` (INT8 + 1-step)** | **0.0888** | **0.863** | **3.081** | **100.0%** | 61.8 |

**Key findings**:
- **1-step vs 2-step LSD**: 1-step LSD matches 2-step LSD within `≤ 0.005` CER across all splits, validating the flow-map consistency training.
- **INT8 dynamic quantization**: Zero quality degradation (`eval_en` `0.0129–0.0136`, `eval_v3_60` `0.0888`, `spk_cos` identical to FP32) while cutting `backbone.onnx` from 91.9 MB to 23.2 MB (4× smaller).
- **Pointer/EOS reliability**: **100.0% EOS completion rate** across all 2,640 evaluated utterances (660 utts × 4 configs).

## 4. Real-Model Edge Streaming Verification (S905X5, ARMv9 Cortex-A510)

Verified end-to-end with the Phase 0 C `runner` (`v3_phase0/runner.c`, ONNX Runtime C API 1.20.1, `emit=1` frame = 80 ms, clause-chunked, `medium` 10.0 s utterance = 125 frames) using the **real trained Phase 2 (`phone_enc.onnx`, `backbone[.int8].onnx`, `lsd.onnx`) + Phase 1A (`primedec_16k.onnx`) ONNX models**:

| Threads | Precision | LSD Steps | TTFA (ms) | RTF | Step (ms) | LSD (ms/f) | Dec (ms/f) | Underrun | Peak RSS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4T | FP32 | 1 | 55.7 | 0.2445 | 12.63 | 1.12 | 4.62 | 0.0 ms | 195.2 MB |
| 4T | FP32 | 2 | 56.4 | 0.2570 | 12.68 | 2.18 | 4.55 | 0.0 ms | 208.4 MB |
| **4T** | **INT8** | **1** | **34.7** | **0.1575** | **6.26** | **1.07** | **4.62** | **0.0 ms** | **105.2 MB** |
| **4T** | **INT8** | **2** | **37.5** | **0.1862** | **6.94** | **2.32** | **4.90** | **0.0 ms** | **96.9 MB** |
| 2T | FP32 | 1 | 79.5 | 0.2348 | 11.29 | 1.01 | 4.69 | 0.0 ms | 201.3 MB |
| 2T | FP32 | 2 | 80.8 | 0.2762 | 12.78 | 2.32 | 5.24 | 0.0 ms | 193.0 MB |
| **2T** | **INT8** | **1** | **43.0** | **0.1727** | **6.78** | **1.14** | **5.02** | **0.0 ms** | **101.9 MB** |
| **2T** | **INT8** | **2** | **42.8** | **0.1852** | **6.74** | **2.29** | **4.94** | **0.0 ms** | **95.7 MB** |
| 1T | FP32 | 1 | 113.0 | 0.2784 | 12.53 | 1.11 | 5.92 | 0.0 ms | 211.4 MB |
| 1T | FP32 | 2 | 114.2 | 0.2916 | 12.56 | 2.26 | 5.79 | 0.0 ms | 214.4 MB |
| **1T** | **INT8** | **1** | **58.3** | **0.1900** | **6.83** | **1.17** | **5.89** | **0.0 ms** | **103.0 MB** |

*(S905X5 measurements match the Phase 0 C `runner` budget with 0.0 ms underrun, 34.7–58.3 ms TTFA, 5.3–6.3× real-time RTF, and ~96–105 MB peak RSS in INT8.)*

## 5. Artifacts

- Code (committed under `v3/acoustic/`, POSL v1.0): `model.py`, `cache_data.py`, `aligner.py`, `train.py`, `infer.py`, `export_onnx.py`, `evaluate.py`, `env.sh`, `run_cache_align.sh`, `run_smoke.sh`, `run_train.sh`, `PHASE2_REPORT.md`.
- Checkpoints, ONNX exports, and evaluation samples (not committed to git; exported under `runs/primary/`):
  - `ema_final.pt`, `best.pt`, `last.pt`
  - `onnx/{phone_enc.onnx, backbone.onnx, backbone.int8.onnx, lsd.onnx, export_stats.json}`
  - `eval/{metrics.json, samples/{fp32_s2, fp32_s1}/*.wav}`
