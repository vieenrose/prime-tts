# PrimeTTS v3 (`PrimeCALM-16k`) — Phase 0 speed skeleton

Exact-shape, **untrained** (random weights) 16 kHz streaming pipeline, benchmarked end to end against
PrimeTTS v2.1. Results and verdict: [PHASE0_BENCHMARK_REPORT.md](PHASE0_BENCHMARK_REPORT.md).

| file | role |
|---|---|
| `gen_models.py` | builds the ONNX graphs (numpy + onnx, no torch) and counts parameters |
| `prepare.py` | int8 dynamic quantization, `.pvoice` KV prefix, parity checks, frontend dictionaries |
| `runner.c` | C frontend + streaming loop on the onnxruntime C API (no per-frame Python) |
| `bench_v21.py` | v2.1 baselines (full pipeline and acoustic-only) |
| `run_bench.sh` | the whole matrix, same script on both hosts |
| `concurrency.sh` | 4 concurrent 1-thread streams, one per core (run after the matrix) |
| `summarize.py` | JSONL results to Markdown tables |
| `fill_report.py` | inserts the tables into the report's `@@...@@` markers |
| `int8check.py` | ORT integer kernels vs exact numpy on every core (run on new CPUs) |
| `guard.sh` | memory guard for a busy shared host |
| `utterances.tsv` | name, number of 12.5 Hz frames, text |
| `results/` | raw JSONL of the runs behind the report |

## Reproduce (on a remote aarch64 host, never on the laptop)

```bash
R=/tmp/primetts-v3-phase0          # isolated benchmark root
# layout: $R/src (this directory)  $R/res (v2.1 text resources)  $R/v21 (v2.1 ONNX)  $R/ort  $R/models
python3 -m venv $R/venv && $R/venv/bin/pip install numpy==1.26.4 onnx onnxruntime==1.20.1
# onnxruntime-linux-aarch64-1.20.1.tgz (official release) unpacked in $R/ort
# from huggingface.co/Luigi/PrimeTTS: v21_mbistft_16k/primetts_v21_3voice.onnx, g2pw_int8/g2pw_int8.onnx -> $R/v21
# from the Jetson demo (not in this repo): app/tts.py, app/prime_frontend.py -> $R/src
#                                          tts_res/{cmudict.txt,g2pen.bin,g2pw.json,symbol_table.json,vocab.txt} -> $R/res
cd $R
venv/bin/python src/gen_models.py models/primary
venv/bin/python src/gen_models.py models/slim --d 384 --heads 6 --ffn 1536
venv/bin/python src/prepare.py res models/primary models/slim
O=$R/ort/onnxruntime-linux-aarch64-1.20.1
gcc -O3 -std=gnu11 -mcpu=native src/runner.c -I$O/include -L$O/lib -lonnxruntime -lm -Wl,-rpath,$O/lib -o runner
PY=$R/venv/bin/python THREADS="2:2,3 4:0-3" src/run_bench.sh nano.jsonl
src/concurrency.sh conc.jsonl
```

S905X5 (root under `/data/primetts-v3-phase0`, no compiler on the board): same layout and steps,
with the `runner` binary built on the Jetson Nano copied over, and

```bash
export LD_LIBRARY_PATH=$PWD/ort/onnxruntime-linux-aarch64-1.20.1/lib
venv/bin/python src/int8check.py
PY=$PWD/venv/bin/python THREADS="1:3 2:2,3 4:0-3" src/run_bench.sh x5.jsonl
src/concurrency.sh x5_conc.jsonl
```

## Skeleton simplifications (what is *not* in the numbers)

- Weights are random: audio is noise, the pointer head is computed but the phone pointer and the frame
  count are forced to the benchmark's fixed shape.
- `text_norm` is a minimal C version (full-width folding, numbers); English out-of-vocabulary words are
  spelled letter by letter instead of running a seq2seq.
- The `.pvoice` prefix is produced from random latents; only its shape and cost are meaningful.
- Long text is cut into clause-level chunks, each synthesized from the same `.pvoice` prefix
  (`--nochunk` disables this).
