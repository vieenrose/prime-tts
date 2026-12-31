#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""PrimeTTS v3 lightweight stdlib HTTP streaming server (OpenAI-compatible /v1/audio/speech).

Zero web framework dependencies (stdlib http.server + threading only).
Endpoints:
  GET  /health           -> JSON health & model info
  GET  /v1/voices        -> JSON list of loaded .pvoice voices
  POST /v1/audio/speech  -> OpenAI-compatible JSON body:
       {
         "input": "Hello 你好",
         "voice": "zhtw_default",
         "response_format": "wav" | "pcm",
         "steps": 1 | 2,
         "seed": 1234,
         "stream": true
       }
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
import sys
import threading

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from python.engine import PrimeTTSv3, SAMPLE_RATE, SynthStats, float_to_pcm16
else:
    from .engine import PrimeTTSv3, SAMPLE_RATE, SynthStats, float_to_pcm16


def wav_header(sample_rate: int = SAMPLE_RATE, data_bytes: int = 0xFFFFFFFF) -> bytes:
    """Build 44-byte RIFF/WAVE PCM16 mono header (0xFFFFFFFF for streaming unknown length)."""
    riff_size = 0xFFFFFFFF if data_bytes == 0xFFFFFFFF else (36 + data_bytes)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,              # PCM chunk size
        1,               # PCM format
        1,               # mono
        sample_rate,
        sample_rate * 2, # byte rate
        2,               # block align
        16,              # bits per sample
        b"data",
        data_bytes,
    )


def make_handler(tts: PrimeTTSv3, synth_lock: threading.Lock, default_steps: int = 1):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[primetts-v3] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _write_chunk(self, data: bytes):
            if not data:
                return
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "version": 1,
                    "precision": tts.precision,
                    "default_voice": tts.default_voice,
                    "voices": list(tts.voices.keys()),
                })
            elif self.path == "/v1/voices":
                self._send_json(200, {"voices": tts.list_voices()})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/audio/speech":
                self._send_json(404, {"error": "not found"})
                return
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid JSON: {exc}"})
                return

            text = str(req.get("input", "")).strip()
            if not text:
                self._send_json(400, {"error": "field 'input' is required"})
                return

            voice = req.get("voice") or tts.default_voice
            fmt = str(req.get("response_format", "wav")).lower()
            if fmt not in ("wav", "pcm"):
                self._send_json(400, {"error": f"unsupported response_format {fmt!r}; use 'wav' or 'pcm'"})
                return
            steps = int(req.get("steps", default_steps))
            if steps not in (1, 2):
                self._send_json(400, {"error": "steps must be 1 or 2"})
                return
            seed = int(req.get("seed", 1234))
            temp = float(req.get("temp", 0.45))
            stream = bool(req.get("stream", True))
            chunked_text = bool(req.get("chunked", True))

            try:
                pv = tts.resolve_voice(voice)
            except KeyError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            content_type = "audio/wav" if fmt == "wav" else "audio/pcm; rate=16000; bits=16; channels=1"

            if not stream:
                with synth_lock:
                    wav, stats = tts.synthesize(
                        text=text, voice=pv, steps=steps, temp=temp, seed=seed, chunked=chunked_text
                    )
                pcm = float_to_pcm16(wav)
                body = (wav_header(tts.sample_rate, len(pcm)) + pcm) if fmt == "wav" else pcm
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-PrimeTTS-TTFA-Ms", f"{stats.ttfa_ms:.1f}")
                self.send_header("X-PrimeTTS-RTF", f"{stats.rtf:.4f}")
                self.end_headers()
                self.wfile.write(body)
                return

            # Streaming HTTP/1.1 chunked transfer
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                if fmt == "wav":
                    self._write_chunk(wav_header(tts.sample_rate, 0xFFFFFFFF))
                stats = SynthStats()
                with synth_lock:
                    for frame_wav in tts.synthesize_stream(
                        text=text, voice=pv, steps=steps, temp=temp, seed=seed,
                        chunked=chunked_text, stats=stats,
                    ):
                        self._write_chunk(float_to_pcm16(frame_wav))
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except BrokenPipeError:
                pass

    return Handler


def create_server(
    tts: PrimeTTSv3,
    host: str = "127.0.0.1",
    port: int = 8080,
    default_steps: int = 1,
) -> ThreadingHTTPServer:
    lock = threading.Lock()
    return ThreadingHTTPServer((host, port), make_handler(tts, lock, default_steps=default_steps))


def main():
    ap = argparse.ArgumentParser(description="PrimeTTS v3 HTTP streaming server.")
    ap.add_argument("--bundle", type=Path, required=True, help="Path to PrimeTTS v3 bundle directory")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--precision", choices=("int8", "fp32"), default="int8")
    ap.add_argument("--steps", type=int, choices=(1, 2), default=1)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    tts = PrimeTTSv3(a.bundle, precision=a.precision, threads=a.threads)
    srv = create_server(tts, host=a.host, port=a.port, default_steps=a.steps)
    print(
        f"PrimeTTS v3 server listening on http://{a.host}:{a.port} "
        f"(precision={a.precision}, steps={a.steps}, voices={list(tts.voices.keys())})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
