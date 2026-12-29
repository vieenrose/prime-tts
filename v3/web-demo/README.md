---
title: PrimeTTS v3 Streaming
emoji: 🎙️
colorFrom: green
colorTo: indigo
sdk: static
pinned: false
short_description: Real-time zh-TW/EN streaming TTS + voice cloning (WASM)
models:
  - Luigi/PrimeTTS-v3
---

# PrimeTTS v3 · Real-Time Streaming TTS + Zero-Shot Voice Cloning (WASM)

100% client-side WebAssembly demo for **[PrimeTTS v3 (`PrimeCALM-16k`)](https://huggingface.co/Luigi/PrimeTTS-v3)** — real-time bilingual **Taiwan Mandarin (`zh-TW`) + English** streaming Text-to-Speech and **in-browser Zero-Shot Voice Cloning**, with zero server calls.

## Features

- **Real-Time Streaming TTS (`PrimeCALM-16k`)**:
  - Fetches ~52 MB of INT8 ONNX models + `prime-g2p-tw` Taiwan lexicons lazily from [`Luigi/PrimeTTS-v3`](https://huggingface.co/Luigi/PrimeTTS-v3) and caches them in the browser Cache API.
  - Runs `prime-g2p-tw`, `phone_enc.onnx`, `backbone.int8.onnx` (KV-cache + RoPE + learned 3-way monotonic pointer), 1-step or 2-step `lsd.onnx`, and stateful `primedec_16k.onnx` inside a dedicated Web Worker via `onnxruntime-web` (WASM).
  - Streams 80 ms (1,280-sample) 16 kHz PCM frames directly into an `AudioWorklet` FIFO player so audio starts playing on the first decoded frame.
- **100% In-Browser Zero-Shot Voice Cloning**:
  - Record 3–5 s from your microphone, upload any audio clip (WAV/MP3/M4A/OGG/WebM), or import an existing `.pvoice` file.
  - Lazy-loads `voice_enc.int8.onnx` (~39.4 MB, cached after first use), extracts 12.5 Hz VAE latents, prefills the `backbone.int8.onnx` KV cache, and produces a portable ~60–127 KB `.pvoice` file ready for immediate synthesis and download.

## Local Development

```bash
cd v3/web-demo
npm install
npm run dev          # http://localhost:5173
npm run build        # outputs dist/
npm run test:pvoice  # .pvoice binary round-trip & CRC-32 tests
```

## Licensing & Attribution

- **PrimeTTS v3 code, runtime, and trained weights**: [Prime Open-Source License (POSL) v1.0](https://github.com/vieenrose/prime-tts/blob/v3/LICENSE) (`LicenseRef-Prime-Open-Source-1.0`).
- **Voice Encoder (`voice_enc.int8.onnx`)**: derived from the frozen **Kyutai Mimi** (`kyutai/mimi`) encoder + POSL v1.0 `LinearVAEBottleneck`, distributed under **CC-BY-4.0** with attribution to **Kyutai** (Défossez et al., *"Moshi: a speech-text foundation model for real-time dialogue"*, 2024).
- **Source Code**: [github.com/vieenrose/prime-tts (`v3`)](https://github.com/vieenrose/prime-tts/tree/v3)
