# PrimeTTS v3 Phase 1B — `prime-g2p-tw` Report

**Status:** PASS — all Phase 1B acceptance criteria met.

## 1. Acceptance Criteria Check

| Criterion | Target | Result (`models_v2`) | Status |
|---|---|---|---|
| License hygiene | Clean permissive deps, 0 GPL / BY-ND / BY-SA | POSL v1.0 code & weights; Unihan (Unicode v3), OpenCC (Apache-2.0), CMUdict (BSD-2-Clause); runtime `numpy` + `onnxruntime` only | **PASS** |
| Model size | ≤ 2.2 M params | **2,043,211** params (`poly`: 1,597,061 + `oov`: 446,150) | **PASS** |
| Taiwan polyphone accuracy | ≥ 98 % | **98.23 %** (333 / 339) on frozen `tw_polyphones_300` (FP32 & INT8 identical) | **PASS** |
| Frozen test set | 60 sentences + ≥ 300 polyphones | `eval_v3_60` (60 sents, 0 unknown), `tw_polyphones_300` (339 targets), `tw_confirm_120` (126 hard contextual targets), `eval_big` (36 sents, 0 unknown) | **PASS** |
| ONNX export & edge latency | FP32 / INT8 on Jetson Nano & S905X5 | Exported & verified on Jetson Nano and S905X5: **6.4–9.4 ms** (short), **11.4–19.1 ms** (medium), **23.8–40.5 ms** (long) | **PASS** |

## 2. Model Footprint & Artifacts

Trained on a single GPU and exported as FP32 and INT8 ONNX models (`models_v2`):

| File | Role | Params | Size |
|---|---|---:|---:|
| `poly_fp32.onnx` / `poly_int8.onnx` | Taiwan polyphone disambiguator (`PolyNet`, 3,398 char vocab, 133 bopomofo labels) | 1,597,061 | 6.41 MB / 1.66 MB |
| `oov_fp32.onnx` / `oov_int8.onnx` | English OOV G2P seq2seq | 446,150 | 1.82 MB / 0.56 MB |
| `g2p_meta.json` | Vocabularies & metadata | — | 26 KB |
| **Total** | | **2,043,211** | **8.23 MB FP32 / 2.22 MB INT8** |

## 3. v1 → v2 Iteration (Relabel + Retrain)

1. `relabel.py` scored 250,828 incidental (weak-label) polyphone positions + 4,000 control positions in `poly_train.jsonl` with `google/gemma-4-E4B-it` (Apache-2.0) on GPU:
   - Judge accuracy on constructed control labels: **85.28 %** overall; **89.35 %** at confidence `p ≥ 0.8` (covering 87.6 % of positions).
   - Weak labels kept: **236,140 / 250,828**, of which **19,832** were corrected away from the table default (`poly_train_v2.jsonl`).
2. `run2.sh` retrained `PolyNet` on `poly_train_v2.jsonl` (125,635 train / 2,563 held-out synthetic sentences, 24 epochs), reaching **99.98 %** held-out synthetic accuracy and exporting both FP32 and INT8 ONNX models.

## 4. Frozen Evaluation Results

Full raw output: [results/g2p_eval_v2.json](results/g2p_eval_v2.json).

### Taiwan Polyphone Accuracy

| System | `tw_polyphones_300` (339 targets) | `tw_confirm_120` (126 targets) |
|---|---:|---:|
| `v3_fp32` (v1) | 97.35 % (330/339) | 84.13 % (106/126) |
| **`v3_fp32` (v2)** | **98.23 % (333/339)** | **92.86 % (117/126)** |
| **`v3_int8` (v2)** | **98.23 % (333/339)** | **92.86 % (117/126)** |
| `v3_lexicon_only` (v2) | 92.33 % (313/339) | 78.57 % (99/126) |
| `g2pw_int8` (v2.1 baseline, no overrides) | 84.37 % (286/339) | 98.41 % (124/126) |
| `g2pw_int8+tw_overrides` (v2.1 baseline) | 95.87 % (325/339) | 98.41 % (124/126) |

- INT8 dynamic quantization incurs **0.00 pp** accuracy loss on both polyphone suites.
- On `tw_polyphones_300`, `prime-g2p-tw` v2 outperforms the v2.1 BERT-based `g2pw_int8+tw_overrides` baseline by **+2.36 pp** (and raw `g2pw_int8` by **+13.86 pp**) while using ~50× fewer parameters.
- On `tw_confirm_120` (hard non-lexicon contextual polyphones frozen prior to the v2 iteration), relabeling improved accuracy by **+8.73 pp** (84.13 % → 92.86 %).

### Sentence Coverage & English OOV (`eval_v3_60`, `eval_big`, CMUdict held-out)

| Suite | Metric | `v3_fp32` | `v3_int8` | Baseline (`g2pw+tw` / `g2p_en`) |
|---|---|---:|---:|---:|
| `eval_v3_60` (60 sents, 777 Han, 251 EN) | Unknown chars / Han agree / EN agree | 0 / 97.30 % / 94.02 % | 0 / 97.30 % / 94.02 % | — |
| `eval_big` (36 sents, 313 Han, 138 EN) | Unknown chars / Han agree / EN agree | 0 / 99.36 % / 92.75 % | 0 / 99.36 % / 92.75 % | — |
| CMUdict held-out (6,389 words) | PER / PER (no stress) | **10.00 % / 7.64 %** | **10.02 % / 7.67 %** | 10.67 % / 8.71 % |

## 5. Edge Latency Benchmarks

Measured end-to-end (raw text → phone IDs, median / p90 over 30 runs after warm-up) on the three Phase 0 utterances (`short`: 31 phones, `medium`: 102 phones, `long`: 275 phones). Raw JSONL: [results/bench_nano.jsonl](results/bench_nano.jsonl), [results/bench_x5.jsonl](results/bench_x5.jsonl).

### Jetson Nano (4× Cortex-A57, ONNX Runtime 1.16.3)

| Threads | Precision | Short (median / p90) | Medium (median / p90) | Long (median / p90) | Load |
|---:|---|---:|---:|---:|---:|
| 1 | FP32 | 13.80 / 14.04 ms | 29.71 / 30.01 ms | 65.54 / 65.90 ms | 1000 ms |
| 1 | INT8 | 12.63 / 12.84 ms | 30.15 / 31.29 ms | 67.37 / 67.90 ms | 1087 ms |
| 2 | FP32 | **9.44 / 9.71 ms** | **19.11 / 19.37 ms** | **40.47 / 41.09 ms** | 1003 ms |
| 2 | INT8 | 9.60 / 9.78 ms | 21.58 / 22.21 ms | 46.95 / 47.51 ms | 1135 ms |
| 4 | FP32 | **8.61 / 10.09 ms** | **16.09 / 17.39 ms** | **31.48 / 34.96 ms** | 1034 ms |
| 4 | INT8 | 8.71 / 9.62 ms | 18.38 / 19.82 ms | 39.49 / 41.62 ms | 1167 ms |

### Amlogic S905X5 (4× Cortex-A510, ONNX Runtime 1.20.1)

| Threads | Precision | Short (median / p90) | Medium (median / p90) | Long (median / p90) | Load |
|---:|---|---:|---:|---:|---:|
| 1 | FP32 | 8.89 / 9.40 ms | 18.35 / 18.70 ms | 39.98 / 41.53 ms | 1062 ms |
| 1 | INT8 | **7.63 / 8.02 ms** | **16.60 / 16.79 ms** | **36.21 / 37.05 ms** | 823 ms |
| 2 | FP32 | 7.60 / 7.83 ms | 15.00 / 15.29 ms | **31.48 / 32.05 ms** | 1069 ms |
| 2 | INT8 | **7.20 / 7.29 ms** | **14.81 / 15.05 ms** | 31.77 / 32.21 ms | 828 ms |
| 4 | FP32 | **6.42 / 7.88 ms** | **11.43 / 11.85 ms** | **23.83 / 26.28 ms** | 1039 ms |
| 4 | INT8 | 6.94 / 9.80 ms | 13.27 / 13.64 ms | 28.27 / 29.56 ms | 803 ms |

- On both boards, end-to-end G2P takes **< 10 ms** for a short utterance and **< 20 ms** for a medium utterance at 2 threads, removing the v2.1 g2pW bottleneck (>200 ms) from time-to-first-audio.
- FP32 is slightly faster at 2–4 threads on Cortex-A57 (no SDOT) and at 4 threads on Cortex-A510; INT8 is faster at 1–2 threads on S905X5 and reduces model disk footprint by 3.7× (8.23 MB → 2.22 MB) with identical accuracy.

## 6. Remaining Notes

- Unit tests: 33 / 33 passing (`v3/g2p/tests/test_frontend.py`).
- Remaining 6 errors on `tw_polyphones_300` (`為`×1, `重`×1, `還`×2, `調`×1, `種`×1) and 9 errors on `tw_confirm_120` (`地`×2, `種`×1, `中`×1, `背`×1, `當`×1, `更`×1, `彈`×1, `載`×1) are all contextual disambiguation cases; `tw_polyphones_300` and `tw_confirm_120` ground-truth readings should receive a quick native-speaker spot check before final v3 release.
