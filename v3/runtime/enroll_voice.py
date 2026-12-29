#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Enroll a speaker WAV (3-5 s) into a PrimeTTS v3 .pvoice binary KV-cache prompt (~127 KB FP16).

Pipeline:
  WAV -> mono -> silence trim (RMS VAD) -> resample to 24 kHz
      -> kyutai/mimi encoder + LinearVAEBottleneck (512->32 @ 12.5 Hz)
         (or pre-computed 32-d latent .npy via --latent-npy)
      -> truncate to PV <= 62 frames (~4.96 s)
      -> ONNX backbone.onnx (or backbone.int8.onnx) prefill
      -> write .pvoice v1 binary file

Note: Audio enrollment from WAV uses PyTorch (`kyutai/mimi` + `LinearVAEBottleneck` from `ema_final.pt`).
At inference time, neither PyTorch nor Mimi is required; the runtime loads the `.pvoice` KV cache directly.

Usage:
  python v3/runtime/enroll_voice.py \
      --wav ref_speaker.wav \
      --codec-ckpt ./runs/codec/zhtw_v2/ema_final.pt \
      --backbone ./runs/primary/onnx/backbone.onnx \
      --out voices/my_voice.pvoice
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
V3_ROOT = HERE.parent
for p in (HERE / "python", V3_ROOT / "codec"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pvoice import HEAD_DIM_DEFAULT, N_LAYERS_DEFAULT, PV_MAX, save_pvoice

D_MODEL = 448
Z_DIM = 32
MIMI_SR = 24000
MIMI_FRAME_SAMPLES = 1920  # 80 ms @ 24 kHz (12.5 Hz)


def make_rope_np(start: int, n: int):
    half = HEAD_DIM_DEFAULT // 2
    inv = np.power(10000.0, -np.arange(half, dtype=np.float32) / half)
    pos = np.arange(start, start + n, dtype=np.float32)[:, None]
    ang = pos * inv[None, :]
    c, s = np.cos(ang), np.sin(ang)
    return np.concatenate([c, c], axis=-1), np.concatenate([s, s], axis=-1)


def make_causal_mask_np(n: int):
    m = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        m[i, i + 1:] = -1e9
    return m


def trim_silence(wav: np.ndarray, sr: int, top_db: float = 35.0, pad_ms: float = 80.0) -> np.ndarray:
    """Energy-based leading/trailing silence trim."""
    if len(wav) == 0:
        return wav
    frame = max(1, int(sr * 0.02))
    hop = max(1, int(sr * 0.01))
    if len(wav) <= frame:
        return wav
    n_frames = 1 + (len(wav) - frame) // hop
    rms = np.array([
        np.sqrt(np.mean(wav[i * hop:i * hop + frame] ** 2) + 1e-12)
        for i in range(n_frames)
    ])
    peak = float(rms.max())
    if peak < 1e-6:
        return wav
    thresh = peak * (10.0 ** (-top_db / 20.0))
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return wav
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, int(active[0]) * hop - pad)
    end = min(len(wav), int(active[-1]) * hop + frame + pad)
    return wav[start:end]


def load_and_resample_24k(wav_path: Path, trim: bool = True) -> np.ndarray:
    import soundfile as sf
    wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if trim:
        wav = trim_silence(wav, sr)
    if sr != MIMI_SR:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(MIMI_SR, sr)
        wav = resample_poly(wav, MIMI_SR // g, sr // g).astype(np.float32)
    # Peak-normalize lightly if clipping
    peak = float(np.abs(wav).max())
    if peak > 0.99:
        wav = wav * (0.95 / peak)
    return np.ascontiguousarray(wav, dtype=np.float32)


def encode_wav_to_latents(wav24: np.ndarray, codec_ckpt: Path, device: str = "cpu") -> np.ndarray:
    """Encode 24 kHz mono float32 waveform -> [T, 32] deterministic VAE latents at 12.5 Hz."""
    import torch
    from mimi import encode_latents, load_mimi
    from primedec import LinearVAEBottleneck

    # Truncate to max PV_MAX frames (4.96 s) and pad to multiple of 1920 samples
    max_samples = PV_MAX * MIMI_FRAME_SAMPLES
    if len(wav24) > max_samples:
        wav24 = wav24[:max_samples]
    rem = len(wav24) % MIMI_FRAME_SAMPLES
    if rem:
        wav24 = np.pad(wav24, (0, MIMI_FRAME_SAMPLES - rem))

    mimi = load_mimi(device=device)
    ck = torch.load(codec_ckpt.expanduser(), map_location="cpu", weights_only=True)
    bn = LinearVAEBottleneck()
    bn_sd = ck.get("ema_bn") or ck.get("bottleneck_ema") or ck.get("bottleneck")
    if bn_sd is None:
        raise KeyError(f"No bottleneck weights found in {codec_ckpt}")
    bn.load_state_dict(bn_sd)
    bn.eval().to(device)

    with torch.inference_mode():
        w = torch.from_numpy(wav24)[None, None, :].to(device)
        h = encode_latents(mimi, w)  # [1, T, 512]
        mu = bn.encode(h.transpose(1, 2))  # [1, 32, T]
        z = mu[0].transpose(0, 1).cpu().numpy().astype(np.float32)
    return z[:PV_MAX]


def prefill_backbone_kv(backbone_onnx: Path, prompt_z: np.ndarray, threads: int = 4) -> np.ndarray:
    """Run ONNX backbone prefill on prompt_z [P, 32] -> KV array [8, 2, P, 64] float32."""
    pz = np.ascontiguousarray(prompt_z[:PV_MAX], dtype=np.float32)
    P = len(pz)
    if P == 0:
        return np.zeros((N_LAYERS_DEFAULT, 2, 0, HEAD_DIM_DEFAULT), dtype=np.float32)

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    bb = ort.InferenceSession(str(backbone_onnx.expanduser()), so, providers=["CPUExecutionProvider"])

    kv_in = {
        f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": np.zeros((0, HEAD_DIM_DEFAULT), dtype=np.float32)
        for j in range(2 * N_LAYERS_DEFAULT)
    }
    cos, sin = make_rope_np(0, P)
    mask = make_causal_mask_np(P)
    out = bb.run(None, {
        "x": np.zeros((P, D_MODEL), dtype=np.float32),
        "z": pz,
        "cos": cos,
        "sin": sin,
        "mask": mask,
        **kv_in,
    })
    kv = np.zeros((N_LAYERS_DEFAULT, 2, P, HEAD_DIM_DEFAULT), dtype=np.float32)
    for l in range(N_LAYERS_DEFAULT):
        kv[l, 0] = out[2 + 2 * l]
        kv[l, 1] = out[2 + 2 * l + 1]
    return kv


def main():
    ap = argparse.ArgumentParser(description="Enroll a reference WAV into a PrimeTTS v3 .pvoice file.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--wav", type=Path, help="Input 3-5 s reference WAV file")
    src.add_argument("--latent-npy", type=Path, help="Precomputed [T, 32] float32/float16 latent .npy file")
    ap.add_argument("--codec-ckpt", type=Path, default=None, help="Phase 1A ema_final.pt (required with --wav)")
    ap.add_argument("--backbone", type=Path, required=True, help="Path to backbone.onnx or backbone.int8.onnx")
    ap.add_argument("--out", type=Path, required=True, help="Output .pvoice file path")
    ap.add_argument("--max-frames", type=int, default=PV_MAX, help="Max prompt frames (default 62 ~= 4.96 s)")
    ap.add_argument("--no-trim", action="store_true", help="Disable RMS silence trimming")
    ap.add_argument("--fp32", action="store_true", help="Store KV payload in FP32 instead of FP16")
    ap.add_argument("--device", type=str, default="cpu", help="PyTorch device for Mimi encoder (cpu or cuda)")
    ap.add_argument("--threads", type=int, default=4, help="ORT CPU threads for backbone prefill")
    a = ap.parse_args()

    max_f = min(max(1, a.max_frames), PV_MAX)
    if a.wav:
        if not a.codec_ckpt:
            ap.error("--codec-ckpt is required when enrolling from --wav")
        wav24 = load_and_resample_24k(a.wav.expanduser(), trim=not a.no_trim)
        prompt_z = encode_wav_to_latents(wav24, a.codec_ckpt, device=a.device)[:max_f]
    else:
        prompt_z = np.load(str(a.latent_npy.expanduser())).astype(np.float32)[:max_f]

    kv = prefill_backbone_kv(a.backbone, prompt_z, threads=a.threads)
    precision_hint = 1 if "int8" in a.backbone.name.lower() else 0
    out_path = save_pvoice(a.out.expanduser(), kv, fp16=not a.fp32, precision_hint=precision_hint)
    print(
        f"Enrolled {out_path} ({out_path.stat().st_size / 1024:.1f} KB, "
        f"pv_frames={kv.shape[2]} [{kv.shape[2] * 0.08:.2f}s], dtype={'fp32' if a.fp32 else 'fp16'})"
    )


if __name__ == "__main__":
    main()
