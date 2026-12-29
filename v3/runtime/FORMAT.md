<!-- SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 -->
# PrimeTTS v3 Bundle & `.pvoice` Binary Format Specification (v1)

This document specifies the self-contained model bundle layout (`bundle.json`) and the binary speaker-prompt format (`.pvoice`) consumed by both the Python (`v3/runtime/python/`) and C (`v3/runtime/c/`) PrimeTTS v3 (`PrimeCALM-16k`) streaming runtimes.

---

## 1. Bundle Directory Layout

A PrimeTTS v3 bundle is a self-contained directory with no external runtime dependencies beyond ONNX Runtime (and `numpy` for the Python binding):

```text
<bundle_dir>/
├── bundle.json                 # Manifest (schema v1), architecture constants, SHA-256 checksums
├── models/
│   ├── phone_enc.onnx          # Phoneme + tone + lang encoder (~5.1 MB)
│   ├── backbone.onnx           # 8-layer MQA causal Transformer, FP32 (~91.9 MB, optional in INT8-only bundles)
│   ├── backbone.int8.onnx      # 8-layer MQA causal Transformer, INT8 (~23.2 MB)
│   ├── lsd.onnx                # Flow-map LSD latent head (~7.6 MB)
│   ├── primedec_16k.onnx       # Causal stateful 16 kHz neural vocoder (~13.9 MB)
│   ├── poly_fp32.onnx          # Mandarin polyphone disambiguator, FP32 (~6.4 MB, optional in INT8-only)
│   ├── poly_int8.onnx          # Mandarin polyphone disambiguator, INT8 (~1.7 MB)
│   ├── oov_fp32.onnx           # English OOV G2P, FP32 (~1.8 MB, optional in INT8-only)
│   ├── oov_int8.onnx           # English OOV G2P, INT8 (~0.56 MB)
│   ├── g2p_meta.json           # Polyphone/OOV vocabulary & label metadata
│   └── oov_info.json           # OOV G2P metadata
├── g2p/
│   ├── symbol_table.json       # Unified 88-symbol v3 phone table
│   ├── chars.tsv               # Base Han character readings
│   ├── tw_chars.tsv            # Taiwan Mandarin single-char overrides
│   ├── s2tw.tsv                # Simplified -> Traditional Taiwan character map
│   ├── lexicon_tw.tsv          # Taiwan Mandarin multi-char word readings
│   ├── polyphones.src          # Polyphone candidates and locked words
│   ├── tw_overrides.tsv        # Taiwan Mandarin & English overrides
│   ├── cmudict.txt.gz          # English pronunciation dictionary
│   └── g2p_c.tsv               # Pre-resolved flat G2P table for the zero-dependency C runtime
└── voices/
    ├── <voice_name>.pvoice     # Enrolled speaker KV-cache prompts (~127 KB each in FP16)
    └── ...
```

### `bundle.json` Schema (v1)

```json
{
  "format": "primetts-v3-bundle",
  "version": 1,
  "license": "LicenseRef-Prime-Open-Source-1.0",
  "architecture": {
    "d_model": 448,
    "n_layers": 8,
    "n_heads": 7,
    "head_dim": 64,
    "z_dim": 32,
    "pv_max": 62,
    "sample_rate": 16000,
    "frame_samples": 1280,
    "frame_rate_hz": 12.5,
    "max_stay": 8,
    "dec_state_shapes": [[1, 32, 6], "..."]
  },
  "precisions": {
    "int8": {
      "backbone": "models/backbone.int8.onnx",
      "poly": "models/poly_int8.onnx",
      "oov": "models/oov_int8.onnx"
    },
    "fp32": {
      "backbone": "models/backbone.onnx",
      "poly": "models/poly_fp32.onnx",
      "oov": "models/oov_fp32.onnx"
    }
  },
  "shared_models": {
    "phone_enc": "models/phone_enc.onnx",
    "lsd": "models/lsd.onnx",
    "decoder": "models/primedec_16k.onnx",
    "g2p_meta": "models/g2p_meta.json",
    "oov_info": "models/oov_info.json"
  },
  "g2p": {
    "data_dir": "g2p",
    "c_table": "g2p/g2p_c.tsv"
  },
  "default_precision": "int8",
  "default_voice": "zhtw_default",
  "voices": {
    "zhtw_default": "voices/zhtw_default.pvoice"
  },
  "sha256": {
    "models/phone_enc.onnx": "<hex>",
    "...": "<hex>"
  }
}
```

---

## 2. `.pvoice` Binary Format (v1)

A `.pvoice` file stores the precomputed 8-layer MQA Transformer KV-cache prefix for a speaker prompt (`0 <= PV <= 62` frames @ 12.5 Hz, up to ~4.96 s of reference speech). At inference time, the runtime loads the KV prefix directly without running the audio encoder or prompt prefill, eliminating speaker-encoding latency.

All multi-byte integers and floats are **little-endian**.

### Fixed 64-Byte Header

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 8 | `char[8]` | `magic` | ASCII `"PVOICE01"` (`50 56 4F 49 43 45 30 31`) |
| 8 | 4 | `uint32` | `version` | Format version (`1`) |
| 12 | 4 | `uint32` | `flags` | Bit 0: dtype (`0` = IEEE-754 `float16`, `1` = IEEE-754 `float32`). Bits 1..31 reserved (`0`). |
| 16 | 4 | `uint32` | `n_layers` | Number of Transformer layers (`8`) |
| 20 | 4 | `uint32` | `head_dim` | MQA KV head dimension (`64`) |
| 24 | 4 | `uint32` | `pv_frames` | Number of prompt frames (`0 <= pv_frames <= 62`) |
| 28 | 4 | `uint32` | `sample_rate` | Target synthesis sample rate (`16000`) |
| 32 | 4 | `uint32` | `precision_hint` | Backbone precision used during enrollment (`0` = FP32, `1` = INT8) |
| 36 | 4 | `uint32` | `payload_crc32` | IEEE CRC-32 (`zlib.crc32`) over the raw payload bytes |
| 40 | 24 | `uint8[24]` | `reserved` | Zero-filled (`0x00`) for future extensions |

### Payload Layout

Immediately following the 64-byte header is a contiguous row-major tensor of shape:

```text
[n_layers, 2, pv_frames, head_dim]
```

where index `0` along axis 1 is Key (`pk{layer}`) and index `1` is Value (`pv{layer}`).

- **FP16 (`flags & 1 == 0`, default)**:
  - Payload size: `n_layers * 2 * pv_frames * head_dim * 2` bytes
  - For `n_layers=8, head_dim=64, pv_frames=62`: `126,976` bytes + `64`-byte header = **`127,040` bytes (~124.1 KiB / 127.0 KB)**.
- **FP32 (`flags & 1 == 1`)**:
  - Payload size: `n_layers * 2 * pv_frames * head_dim * 4` bytes
  - For `n_layers=8, head_dim=64, pv_frames=62`: `253,952` bytes + `64`-byte header = **`254,016` bytes (~248.1 KiB / 254.0 KB)**.

### Enrollment Workflow

1. Load any 3–5 s mono/stereo reference WAV, mix to mono, and trim leading/trailing silence (RMS energy VAD with short margin).
2. Resample to 24 kHz and extract 512-d continuous latents at 12.5 Hz using `kyutai/mimi` encoder, then project to 32-d via `LinearVAEBottleneck` (`ema_final.pt`).
3. Truncate to `PV <= 62` frames (`[PV, 32]`).
4. Run `backbone.onnx` (or `backbone.int8.onnx`) once with `x = zeros(PV, 448)`, `z = prompt_z`, RoPE positions `0..PV-1`, causal mask, and empty initial KV cache.
5. Stack the resulting 16 KV tensors `[nk0, nv0, ..., nk7, nv7]` into `[8, 2, PV, 64]`, convert to `float16` (default) or `float32`, compute CRC-32, and write the `.pvoice` file.
