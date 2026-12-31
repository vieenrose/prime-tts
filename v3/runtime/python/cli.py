#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""PrimeTTS v3 Python CLI: synthesize text to WAV or streaming raw 16 kHz s16le PCM.

Usage:
  python -m v3.runtime.python.cli --bundle ./bundle \
      --voice zhtw_default --text "你好，這是 PrimeTTS v3 串流語音測試。" --out out.wav
"""
import argparse
import json
import sys
from pathlib import Path

# Support both `python -m v3.runtime.python.cli` and direct `python cli.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from python.engine import PrimeTTSv3, SynthStats, float_to_pcm16, write_wav
else:
    from .engine import PrimeTTSv3, SynthStats, float_to_pcm16, write_wav


def main():
    ap = argparse.ArgumentParser(description="PrimeTTS v3 streaming TTS CLI (NumPy + ONNX Runtime).")
    ap.add_argument("--bundle", type=Path, required=True, help="Path to PrimeTTS v3 bundle directory")
    ap.add_argument("--voice", type=str, default=None, help="Voice name in bundle or path to .pvoice file")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", type=str, help="Input text to synthesize")
    src.add_argument("--text-file", type=Path, help="UTF-8 text file to synthesize")
    ap.add_argument("--out", type=Path, default=None, help="Output WAV path (required unless --stream)")
    ap.add_argument("--stream", action="store_true", help="Stream raw 16 kHz 16-bit LE mono PCM to stdout")
    ap.add_argument("--steps", type=int, choices=(1, 2), default=1, help="LSD flow-map steps (1 or 2)")
    ap.add_argument("--precision", choices=("int8", "fp32"), default="int8", help="Model precision")
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op CPU threads")
    ap.add_argument("--seed", type=int, default=1234, help="PRNG seed")
    ap.add_argument("--temp", type=float, default=0.45, help="Initial noise temperature")
    ap.add_argument("--no-normalize", action="store_true", help="Disable loudness normalizer / peak limiter")
    ap.add_argument("--no-chunk", action="store_true", help="Disable clause-level streaming chunking")
    ap.add_argument("--verify", action="store_true", help="Verify bundle SHA-256 checksums before loading")
    a = ap.parse_args()

    if not a.stream and not a.out:
        ap.error("Specify --out <file.wav> or --stream")

    text = a.text if a.text is not None else a.text_file.expanduser().read_text("utf-8").strip()
    tts = PrimeTTSv3(a.bundle, precision=a.precision, threads=a.threads, verify_checksums=a.verify)

    if a.stream:
        stats = SynthStats()
        out_buf = sys.stdout.buffer
        for pcm in tts.synthesize_stream(
            text=text,
            voice=a.voice,
            steps=a.steps,
            temp=a.temp,
            seed=a.seed,
            chunked=not a.no_chunk,
            normalize=not a.no_normalize,
            stats=stats,
        ):
            out_buf.write(float_to_pcm16(pcm))
            out_buf.flush()
        print(json.dumps(stats.to_dict()), file=sys.stderr, flush=True)
    else:
        wav, stats = tts.synthesize(
            text=text,
            voice=a.voice,
            steps=a.steps,
            temp=a.temp,
            seed=a.seed,
            chunked=not a.no_chunk,
            normalize=not a.no_normalize,
        )
        write_wav(a.out.expanduser(), wav, sample_rate=tts.sample_rate)
        print(json.dumps(stats.to_dict()), flush=True)


if __name__ == "__main__":
    main()
