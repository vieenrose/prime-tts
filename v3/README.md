# PrimeTTS v3 (`v3/`)

This directory contains the **Prime Open-Source License (POSL) v1.0** source code, evaluation sets, and reports for **PrimeTTS v3 (`PrimeCALM-16k`)**.

For the full project overview, architecture diagram, zero-shot voice cloning (`.pvoice`) workflow, roadmap, and verified benchmark tables across Phases 0, 1A, 1B, 2, and 3, see the repository root [`README.md`](../README.md).

## Contents

| Path | Description |
|---|---|
| [`codec/`](codec/) | **Phase 1A (PASS, `zhtw_v2`)**: `PrimeDec-16k` causal 16 kHz streaming decoder, `LinearVAEBottleneck` (`512 → 32`), `kyutai/mimi` wrapper, training/eval/ONNX export scripts, and [`PHASE1A_REPORT.md`](codec/PHASE1A_REPORT.md). |
| [`g2p/`](g2p/) | **Phase 1B (PASS)**: `prime-g2p-tw` bilingual `zh-TW` + English frontend (`PolyNet` + `OOVNet`), data provenance, training/relabeling scripts, unit tests, edge latency benchmarks, and [`PHASE1B_REPORT.md`](g2p/PHASE1B_REPORT.md). |
| [`acoustic/`](acoustic/) | **Phase 2 (PASS)**: `PrimeCALM-16k` causal AR acoustic model + LSD flow-map head (`26.14M` params), CTC aligner, training/eval/ONNX export scripts, and [`PHASE2_REPORT.md`](acoustic/PHASE2_REPORT.md). |
| [`runtime/`](runtime/) | **Phase 3 (PASS)**: PyTorch-free production streaming runtime (Python + C11 `prime_tts_v3`), `.pvoice` v1 format, bundle packer, CLI, OpenAI-compatible HTTP server, [`README.md`](runtime/README.md), and [`PHASE3_REPORT.md`](runtime/PHASE3_REPORT.md). |
| [`eval/`](eval/) | Frozen G2P evaluation suites (`eval_v3_60`, `tw_polyphones_300`, `tw_confirm_120`, `eval_big`) and `eval_g2p.py`. |
| [`LICENSE`](LICENSE) | Prime Open-Source License (POSL) v1.0 (applies to `v3/` and `v3_phase0/`). |
| [`NOTICE`](NOTICE) | Copyright and third-party attributions, including **CC-BY-4.0** attribution for `kyutai/mimi` weights. |
| [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | Detailed third-party model and evaluation tool notices (see also [`g2p/THIRD_PARTY_NOTICES.md`](g2p/THIRD_PARTY_NOTICES.md)). |

See [`../v3_phase0/`](../v3_phase0/) for the Phase 0 untrained speed skeleton and [`PHASE0_BENCHMARK_REPORT.md`](../v3_phase0/PHASE0_BENCHMARK_REPORT.md).

## Quick Verification

```bash
python3 -m unittest discover -s v3/g2p/tests
```
