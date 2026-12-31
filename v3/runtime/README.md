<!-- SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 -->
# PrimeTTS v3 Production Streaming Runtime (`PrimeCALM-16k`)

PyTorch-free production inference runtimes (Python + C) for **PrimeTTS v3 (`PrimeCALM-16k`)**, licensed under **POSL v1.0** (`SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0`).

- **INT8 ONNX bundle footprint**: **52.0 MB** (`phone_enc.onnx` + `backbone.int8.onnx` + `lsd.onnx` + `primedec_16k.onnx` + `poly_int8.onnx` + `oov_int8.onnx`)
- **Zero-shot speaker prompts (`.pvoice`)**: ~58–127 KB FP16 binary KV-cache prefix (up to 62 frames / 4.96 s @ 12.5 Hz)
- **Streaming audio**: 16 kHz mono 16-bit PCM, 80 ms (1,280 samples) per frame, clause-chunked low TTFA, learned 3-way monotonic pointer with true EOS & anti-stall guard

---

> C11 and Python share the same defaults: `temp=0.45` and streaming loudness normalization with a peak limiter. Pass `--no-normalize` (C and Python CLI) for the raw decoder output.

## Directory Layout

- [`FORMAT.md`](FORMAT.md): Self-contained bundle manifest (`bundle.json`) and binary `.pvoice` v1 format specification.
- [`pack_bundle.py`](pack_bundle.py): Assembles a versioned, SHA-256-verified bundle directory + pre-resolved C G2P table (`g2p/g2p_c.tsv`).
- [`enroll_voice.py`](enroll_voice.py): Enrolls any 3–5 s reference WAV into a `.pvoice` KV-cache file (uses PyTorch `kyutai/mimi` + `LinearVAEBottleneck` offline; inference itself is 100% PyTorch-free).
- [`python/`](python/): Pure `numpy` + `onnxruntime` runtime (`engine.py`, `pvoice.py`), CLI (`cli.py`), and zero-dependency stdlib HTTP streaming server (`server.py`).
- [`c/`](c/): Zero-Python C11 streaming library and CLI (`prime_tts_v3`) using the ONNX Runtime C API, with full `prime-g2p-tw` parity.
- [`tests/`](tests/): Unit, integration, HTTP streaming, Python-vs-C parity (`eval_v3_60`), and ASR/UTMOS/SpkSim evaluation scripts.
- [`PHASE3_REPORT.md`](PHASE3_REPORT.md): Verification, parity, quality, and edge benchmark report.

---

## 1. Enroll a Voice & Pack a Bundle

```bash
# Enroll a 3-5 s speaker WAV into a ~127 KB FP16 .pvoice file
python3 v3/runtime/enroll_voice.py \
  --wav /path/to/reference_speaker.wav \
  --codec-ckpt /path/to/ema_final.pt \
  --backbone /path/to/backbone.onnx \
  --out ./voices/speaker.pvoice

# Pack a self-contained bundle (use --int8-only for a ~52 MB deployment bundle)
python3 v3/runtime/pack_bundle.py \
  --out ./bundle \
  --acoustic-dir /path/to/acoustic_onnx \
  --codec-onnx /path/to/primedec_16k.onnx \
  --g2p-model-dir /path/to/g2p_models_v2 \
  --voices-dir ./voices \
  --default-voice speaker
```

---

## 2. Python Runtime (Zero PyTorch)

Requirements: `numpy`, `onnxruntime` (CPU).

### Python API

```python
from v3.runtime.python import PrimeTTSv3

tts = PrimeTTSv3("./bundle", precision="int8", threads=4)

# Frame-by-frame streaming (80 ms / 1,280 samples per frame @ 16 kHz)
for pcm_chunk in tts.synthesize_stream("中央氣象署表示，明天起東北季風增強。", voice="zhtw_default", steps=1):
    # pcm_chunk: np.ndarray float32 [1280]
    ...

# Full utterance
wav, stats = tts.synthesize("The new API supports streaming audio.", voice="en_default", steps=1)
print(stats.to_dict())
```

### CLI

```bash
# Write WAV file
python3 v3/runtime/python/cli.py \
  --bundle ./bundle --voice zhtw_default --steps 1 --precision int8 \
  --text "你好，這是 PrimeTTS v3 串流語音測試。" --out out.wav

# Stream raw 16 kHz s16le mono PCM to stdout
python3 v3/runtime/python/cli.py \
  --bundle ./bundle --voice zhtw_default --stream \
  --text "Hello from PrimeTTS v3!" | aplay -f S16_LE -r 16000 -c 1
```

### HTTP Streaming Server (OpenAI-Compatible)

```bash
python3 v3/runtime/python/server.py --bundle ./bundle --host 0.0.0.0 --port 8080 --precision int8 --steps 1
```

Endpoints:
- `GET /health` — server health and loaded precision/voices
- `GET /v1/voices` — list of bundled `.pvoice` voices
- `POST /v1/audio/speech` — OpenAI-compatible JSON body (`input`, `voice`, `response_format`: `wav` or `pcm`, `steps`: `1` or `2`, `stream`: `true`/`false`)

```bash
curl -s http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"今天天氣真好，我們去喝杯咖啡吧。","voice":"zhtw_default","response_format":"wav","stream":true}' \
  --output speech.wav
```

---

## 3. C Streaming Engine (Zero Python)

Requirements: C11 compiler (`gcc`/`clang`) and ONNX Runtime C SDK (tested with v1.20.1 on `x86_64` and `aarch64`).

```bash
make -C v3/runtime/c ORT_DIR=/path/to/onnxruntime-linux-aarch64-1.20.1

# Synthesize WAV
./v3/runtime/c/prime_tts_v3 \
  --bundle ./bundle --voice zhtw_default --int8 --steps 1 --threads 4 \
  --text "中央氣象署表示，明天起東北季風增強。" --out out.wav

# Stream raw 16 kHz s16le mono PCM to stdout
./v3/runtime/c/prime_tts_v3 \
  --bundle ./bundle --voice zhtw_default --int8 --steps 1 --threads 2 \
  --text "Hello world!" --stdout-pcm > out.pcm

# Benchmark TSV (id<TAB>text)
./v3/runtime/c/prime_tts_v3 \
  --bundle ./bundle --voice zhtw_default --int8 --steps 1 --threads 4 \
  --bench-utts bench_utts.tsv --warmup 2 --runs 5
```

---

## 4. Running Tests

```bash
PRIMETTS_BUNDLE=./bundle \
PRIMETTS_C_BIN=./v3/runtime/c/prime_tts_v3 \
python3 v3/runtime/tests/test_runtime.py
```
