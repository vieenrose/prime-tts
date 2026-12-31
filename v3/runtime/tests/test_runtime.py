#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Unit and integration tests for PrimeTTS v3 Phase 3 runtime (Python + C + HTTP server).

Run with:
  pytest v3/runtime/tests/test_runtime.py \
      [--bundle ./bundle] \
      [--c-bin ./v3/runtime/c/prime_tts_v3]
Or via environment variables:
  PRIMETTS_BUNDLE=... PRIMETTS_C_BIN=... pytest -v v3/runtime/tests/test_runtime.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import urllib.request
import wave

import numpy as np
try:
    import pytest
except ImportError:
    pytest = None

HERE = Path(__file__).resolve().parent
RUNTIME_DIR = HERE.parent
V3_DIR = RUNTIME_DIR.parent
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from python import cli
from python.engine import PrimeTTSv3, SynthStats, chunk_text
from python.pvoice import HEAD_DIM_DEFAULT, N_LAYERS_DEFAULT, load_pvoice, save_pvoice
from python.server import create_server

BUNDLE_ENV = os.environ.get("PRIMETTS_BUNDLE")
CBIN_ENV = os.environ.get("PRIMETTS_C_BIN")
EVAL_60 = V3_DIR / "eval" / "eval_v3_60.jsonl"


# ---------------------------------------------------------------------------
# Unit tests (no model bundle required)
# ---------------------------------------------------------------------------
def test_pvoice_roundtrip_fp16_and_fp32(tmp_path):
    rng = np.random.default_rng(42)
    kv = rng.standard_normal((N_LAYERS_DEFAULT, 2, 37, HEAD_DIM_DEFAULT)).astype(np.float32)

    p16 = tmp_path / "spk_fp16.pvoice"
    save_pvoice(p16, kv, fp16=True, precision_hint=1)
    assert p16.stat().st_size == 64 + N_LAYERS_DEFAULT * 2 * 37 * HEAD_DIM_DEFAULT * 2
    loaded16 = load_pvoice(p16)
    assert loaded16.pv_frames == 37
    assert not loaded16.stored_fp32
    assert loaded16.precision_hint == 1
    assert np.allclose(loaded16.kv, kv.astype(np.float16).astype(np.float32), atol=1e-6)

    p32 = tmp_path / "spk_fp32.pvoice"
    save_pvoice(p32, kv, fp16=False, precision_hint=0)
    assert p32.stat().st_size == 64 + N_LAYERS_DEFAULT * 2 * 37 * HEAD_DIM_DEFAULT * 4
    loaded32 = load_pvoice(p32)
    assert loaded32.stored_fp32
    assert np.array_equal(loaded32.kv, kv)

    # Corruption detection via CRC32
    raw = bytearray(p16.read_bytes())
    raw[-1] ^= 0xFF
    bad = tmp_path / "bad.pvoice"
    bad.write_bytes(bytes(raw))
    try:
        load_pvoice(bad)
        raise AssertionError("Expected CRC32 ValueError")
    except ValueError as exc:
        assert "CRC32" in str(exc)


def test_pvoice_empty_zero_frames(tmp_path):
    kv0 = np.zeros((N_LAYERS_DEFAULT, 2, 0, HEAD_DIM_DEFAULT), dtype=np.float32)
    p0 = tmp_path / "empty.pvoice"
    save_pvoice(p0, kv0, fp16=True)
    assert p0.stat().st_size == 64
    loaded = load_pvoice(p0)
    assert loaded.pv_frames == 0
    feed = loaded.to_ort_feed()
    assert len(feed) == 2 * N_LAYERS_DEFAULT
    assert feed["pk0"].shape == (0, HEAD_DIM_DEFAULT)


def test_clause_chunking():
    text = "中央氣象署表示，明天起東北季風增強，北部氣溫明顯下降，出門記得多穿一件外套。"
    ch = chunk_text(text, first=8.0, later=24.0)
    assert len(ch) >= 2
    assert "".join(ch) == text
    assert len(ch[0]) <= 16  # low TTFA first chunk (hard cap ~1.6 * first_weight)

    en = "The new API supports streaming audio with very low latency. Please test it today!"
    ch_en = chunk_text(en, first=8.0, later=24.0)
    assert len(ch_en) == 2


def test_cli_default_temp_and_normalize(monkeypatch, tmp_path):
    seen = {}

    class FakeTTS:
        sample_rate = 16000

        def __init__(self, *args, **kwargs):
            pass

        def synthesize(self, **kwargs):
            seen.update(kwargs)
            return np.zeros(1280, dtype=np.float32), SynthStats()

    monkeypatch.setattr(cli, "PrimeTTSv3", FakeTTS)
    argv = ["cli", "--bundle", str(tmp_path), "--text", "hi", "--out", str(tmp_path / "o.wav")]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert seen["temp"] == 0.45 and seen["normalize"] is True
    monkeypatch.setattr(sys, "argv", argv + ["--no-normalize"])
    cli.main()
    assert seen["normalize"] is False


def test_server_default_temp():
    seen = {}

    class FakeTTS:
        sample_rate = 16000
        default_voice = "v"

        def resolve_voice(self, voice):
            return None

        def synthesize(self, **kwargs):
            seen.update(kwargs)
            return np.zeros(1280, dtype=np.float32), SynthStats()

    srv = create_server(FakeTTS(), host="127.0.0.1", port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.server_address[1]}/v1/audio/speech",
            data=json.dumps({"input": "hi", "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 200
            r.read()
    finally:
        srv.shutdown()
        srv.server_close()
    assert seen["temp"] == 0.45


# ---------------------------------------------------------------------------
# Integration tests (require PRIMETTS_BUNDLE)
# ---------------------------------------------------------------------------
def _make_tts():
    if not BUNDLE_ENV or not Path(BUNDLE_ENV).exists():
        if pytest:
            pytest.skip("PRIMETTS_BUNDLE not set")
        return None
    return PrimeTTSv3(BUNDLE_ENV, precision="int8", threads=4, verify_checksums=True)


if pytest:
    @pytest.fixture(scope="module")
    def tts_int8():
        return _make_tts()


def test_python_streaming_synthesis(tts_int8):
    chunks = list(tts_int8.synthesize_stream("你好，這是串流測試。", steps=1, seed=1234))
    assert len(chunks) >= 3
    assert chunks[0].shape == (1280,)
    wav = np.concatenate(chunks)
    assert np.isfinite(wav).all()
    assert float(np.abs(wav).max()) > 0.01


def test_http_server_endpoints(tts_int8):
    srv = create_server(tts_int8, host="127.0.0.1", port=0, default_steps=1)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
            assert r.status == 200
            h = json.loads(r.read().decode("utf-8"))
            assert h["status"] == "ok"

        with urllib.request.urlopen(f"{base}/v1/voices", timeout=10) as r:
            assert r.status == 200
            v = json.loads(r.read().decode("utf-8"))
            assert len(v["voices"]) >= 1

        # Streaming WAV
        payload = json.dumps({"input": "你好世界。", "response_format": "wav", "stream": True, "steps": 1}).encode()
        req = urllib.request.Request(f"{base}/v1/audio/speech", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            assert r.status == 200
            data = r.read()
            assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
            assert len(data) > 44 + 2560

        # Streaming PCM
        payload = json.dumps({"input": "Hello world.", "response_format": "pcm", "stream": True, "steps": 1}).encode()
        req = urllib.request.Request(f"{base}/v1/audio/speech", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            assert r.status == 200
            data = r.read()
            assert len(data) > 2560 and len(data) % 2 == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_python_vs_c_g2p_parity_eval60(tts_int8):
    if not CBIN_ENV or not Path(CBIN_ENV).exists():
        pytest.skip("PRIMETTS_C_BIN not set")
    rows = [json.loads(line) for line in EVAL_60.read_text("utf-8").splitlines() if line.strip()]
    mismatches = []
    for r in rows:
        py_g = tts_int8.g2p(r["text"])
        proc = subprocess.run(
            [CBIN_ENV, "--bundle", BUNDLE_ENV, "--int8", "--threads", "2", "--dump-g2p", "--text", r["text"]],
            capture_output=True, text=True, check=True,
        )
        c_g = json.loads(proc.stdout)
        if (py_g["phone_ids"] != c_g["phone_ids"] or
                py_g["tone_ids"] != c_g["tone_ids"] or
                py_g["lang_ids"] != c_g["lang_ids"]):
            mismatches.append((r["id"], r["text"], py_g, c_g))
    assert not mismatches, f"{len(mismatches)}/60 G2P mismatches; first={mismatches[0][:2]}"


def test_c_default_temp(tmp_path):
    """The C binary's built-in default must itself be 0.45, independently of Python."""
    if not CBIN_ENV or not Path(CBIN_ENV).exists() or not BUNDLE_ENV:
        pytest.skip("PRIMETTS_C_BIN / PRIMETTS_BUNDLE not set")

    def run(name, *extra):
        out = tmp_path / name
        subprocess.run(
            [CBIN_ENV, "--bundle", BUNDLE_ENV, "--fp32", "--text", "你好世界。", "--out", str(out), *extra],
            capture_output=True, check=True,
        )
        return out.read_bytes()

    default = run("default.wav")
    assert default == run("t045.wav", "--temp", "0.45")
    assert default != run("t070.wav", "--temp", "0.7")


def test_python_vs_c_audio_parity(tts_int8, tmp_path):
    if not CBIN_ENV or not Path(CBIN_ENV).exists():
        pytest.skip("PRIMETTS_C_BIN not set")
    text = "中央氣象署表示，明天起東北季風增強。"
    voice_name = tts_int8.default_voice

    # 1. Exact deterministic FP32 waveform parity (independent of ORT INT8 kernel version)
    tts_fp32 = PrimeTTSv3(BUNDLE_ENV, precision="fp32", threads=4)
    py_wav, py_stats = tts_fp32.synthesize(text, voice=voice_name, steps=1, seed=1234, chunked=True, rng_mode="xorshift")
    c_wav_path = tmp_path / "c_fp32.wav"
    cmd = [
        CBIN_ENV, "--bundle", BUNDLE_ENV, "--fp32", "--threads", "4",
        "--steps", "1", "--seed", "1234", "--text", text, "--out", str(c_wav_path),
    ]
    if voice_name:
        cmd.extend(["--voice", voice_name])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    c_stats = json.loads(proc.stdout.strip())

    with wave.open(str(c_wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    c_wav = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0

    assert c_stats["eos"] == 1
    assert py_stats.eos is True
    assert c_stats["frames"] == py_stats.frames
    assert len(c_wav) == len(py_wav)
    max_err = float(np.abs(c_wav - py_wav).max())
    corr = float(np.corrcoef(c_wav, py_wav)[0, 1])
    assert corr > 0.9999, f"Low Py vs C FP32 correlation: {corr:.6f} (max_err={max_err:.4e})"
    assert max_err < 1e-3, f"Py vs C FP32 max audio diff too high: {max_err:.4e}"

    # 2. Same parity on multi-clause mixed text for every bundled voice (covers the
    #    per-clause normalizer reset), with and without the normalizer.
    mixed = "明天起東北季風增強，北部氣溫下降。Please bring a jacket, and stay warm!"
    for name in tts_fp32.voices:
        for normalize in (True, False):
            py_wav, py_stats = tts_fp32.synthesize(mixed, voice=name, rng_mode="xorshift", normalize=normalize)
            out = tmp_path / f"c_{name}_{int(normalize)}.wav"
            cmd_m = [CBIN_ENV, "--bundle", BUNDLE_ENV, "--fp32", "--voice", name,
                     "--text", mixed, "--out", str(out)]
            if not normalize:
                cmd_m.append("--no-normalize")
            c_m = json.loads(subprocess.run(cmd_m, capture_output=True, text=True, check=True).stdout.strip())
            with wave.open(str(out), "rb") as wf:
                w = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32767.0
            ref = np.clip(py_wav, -1.0, 1.0)
            assert c_m["chunks"] >= 2
            assert c_m["frames"] == py_stats.frames and len(w) == len(ref), (name, normalize)
            assert float(np.abs(w - ref).max()) < 1e-3, (name, normalize, float(np.abs(w - ref).max()))

    # 3. INT8 streaming sanity check in C
    c_i8_wav = tmp_path / "c_int8.wav"
    cmd_i8 = [
        CBIN_ENV, "--bundle", BUNDLE_ENV, "--int8", "--threads", "4",
        "--steps", "1", "--seed", "1234", "--text", text, "--out", str(c_i8_wav),
    ]
    if voice_name:
        cmd_i8.extend(["--voice", voice_name])
    proc_i8 = subprocess.run(cmd_i8, capture_output=True, text=True, check=True)
    c_i8_stats = json.loads(proc_i8.stdout.strip())
    assert c_i8_stats["eos"] == 1 and c_i8_stats["frames"] >= 20


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        for fn in (test_pvoice_roundtrip_fp16_and_fp32, test_pvoice_empty_zero_frames):
            fn(tp)
            print(f"PASS {fn.__name__}", flush=True)
        test_clause_chunking()
        print("PASS test_clause_chunking", flush=True)
        tts = _make_tts()
        if tts is not None:
            test_python_streaming_synthesis(tts)
            print("PASS test_python_streaming_synthesis", flush=True)
            test_http_server_endpoints(tts)
            print("PASS test_http_server_endpoints", flush=True)
            if CBIN_ENV and Path(CBIN_ENV).exists():
                test_python_vs_c_g2p_parity_eval60(tts)
                print("PASS test_python_vs_c_g2p_parity_eval60 (60/60 exact match)", flush=True)
                test_python_vs_c_audio_parity(tts, tp)
                print("PASS test_python_vs_c_audio_parity", flush=True)
    print("ALL TESTS PASSED", flush=True)
