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
    """Robust energy-based leading/trailing silence trim using 95th-percentile frame RMS."""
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
    ref_level = float(np.percentile(rms, 95))
    if ref_level < 1e-6:
        return wav
    thresh = ref_level * (10.0 ** (-top_db / 20.0))
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return wav
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, int(active[0]) * hop - pad)
    end = min(len(wav), int(active[-1]) * hop + frame + pad)
    return wav[start:end]


def select_best_voiced_window(wav24: np.ndarray, max_samples: int = PV_MAX * MIMI_FRAME_SAMPLES) -> np.ndarray:
    """Select the highest voiced-density 4.96 s window when reference audio is longer."""
    if len(wav24) <= max_samples:
        return wav24
    frame = MIMI_FRAME_SAMPLES
    n_frames = len(wav24) // frame
    win_frames = max_samples // frame
    if n_frames <= win_frames:
        return wav24[:max_samples]
    frames = wav24[:n_frames * frame].reshape(n_frames, frame)
    f_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    ref = float(np.percentile(f_rms, 95))
    voiced_thresh = max(1e-4, ref * 0.12)
    best_start, best_score = 0, -1.0
    for start in range(n_frames - win_frames + 1):
        sl = f_rms[start:start + win_frames]
        mask = sl >= voiced_thresh
        score = float(mask.sum()) * 10.0 + float(np.minimum(sl[mask], ref * 1.5).sum())
        if score > best_score:
            best_score = score
            best_start = start
    off = best_start * frame
    return wav24[off:off + max_samples]


def normalize_reference_rms(
    wav24: np.ndarray, target_rms: float = 0.10, knee: float = 0.88, ceiling: float = 0.95
) -> np.ndarray:
    """Active-speech RMS normalize to -20 dBFS (0.10 linear) + soft-knee peak limit <= 0.95."""
    if len(wav24) == 0:
        return wav24
    frame = max(1, int(MIMI_SR * 0.02))
    hop = max(1, int(MIMI_SR * 0.01))
    if len(wav24) > frame:
        n_frames = 1 + (len(wav24) - frame) // hop
        rms = np.array([
            np.sqrt(np.mean(wav24[i * hop:i * hop + frame] ** 2) + 1e-12)
            for i in range(n_frames)
        ])
        ref = float(np.percentile(rms, 95))
        active = rms[rms >= max(1e-4, ref * 0.12)]
        active_rms = float(np.sqrt(np.mean(active ** 2))) if len(active) else float(np.sqrt(np.mean(wav24 ** 2)))
    else:
        active_rms = float(np.sqrt(np.mean(wav24 ** 2)))
    if active_rms < 1e-6:
        return wav24
    gain = min(32.0, max(0.1, target_rms / active_rms))
    out = (wav24 * gain).astype(np.float32)
    ax = np.abs(out)
    over = ax > knee
    if np.any(over):
        headroom = max(1e-4, ceiling - knee)
        out[over] = np.sign(out[over]) * np.minimum(ceiling, knee + headroom * np.tanh((ax[over] - knee) / headroom))
    return np.ascontiguousarray(out, dtype=np.float32)


def load_and_resample_24k(wav_path: Path, trim: bool = True, normalize_rms: bool = True) -> np.ndarray:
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
    wav = select_best_voiced_window(wav, PV_MAX * MIMI_FRAME_SAMPLES)
    if normalize_rms:
        wav = normalize_reference_rms(wav)
    else:
        peak = float(np.abs(wav).max())
        if peak > 0.99:
            wav = wav * (0.95 / peak)
    return np.ascontiguousarray(wav, dtype=np.float32)


def encode_wav_to_latents_onnx(wav24: np.ndarray, voice_enc_onnx: Path, threads: int = 4) -> np.ndarray:
    """Encode 24 kHz mono float32 waveform -> [T, 32] latents using exported voice_enc ONNX (no PyTorch)."""
    max_samples = PV_MAX * MIMI_FRAME_SAMPLES
    if len(wav24) > max_samples:
        wav24 = wav24[:max_samples]
    rem = len(wav24) % MIMI_FRAME_SAMPLES
    if rem:
        wav24 = np.pad(wav24, (0, MIMI_FRAME_SAMPLES - rem))
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(voice_enc_onnx.expanduser()), so, providers=["CPUExecutionProvider"])
    z = sess.run(None, {"wav24": wav24[None, None, :].astype(np.float32)})[0][0]
    return np.ascontiguousarray(z[:PV_MAX], dtype=np.float32)


def encode_wav_to_latents(wav24: np.ndarray, codec_ckpt: Path, device: str = "cpu") -> np.ndarray:
    """Encode 24 kHz mono float32 waveform -> [T, 32] deterministic VAE latents at 12.5 Hz."""
    import torch
    from mimi import load_mimi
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
        enc_out = mimi.encoder(w)
        if hasattr(enc_out, "latents"):
            h = enc_out.latents  # [1, 512, T]
        else:
            h = mimi.encoder_transformer(enc_out.transpose(1, 2), use_cache=False)[0].transpose(1, 2)
            h = mimi.downsample(h)  # [1, 512, T]
        mu = bn.encode(h)  # [1, 32, T]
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
    ap.add_argument("--codec-ckpt", type=Path, default=None, help="Phase 1A ema_final.pt (for PyTorch WAV enrollment)")
    ap.add_argument("--voice-enc", type=Path, default=None, help="Exported voice_enc.int8.onnx (PyTorch-free WAV enrollment)")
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
        wav24 = load_and_resample_24k(a.wav.expanduser(), trim=not a.no_trim)
        if a.voice_enc:
            prompt_z = encode_wav_to_latents_onnx(wav24, a.voice_enc, threads=a.threads)[:max_f]
        elif a.codec_ckpt:
            prompt_z = encode_wav_to_latents(wav24, a.codec_ckpt, device=a.device)[:max_f]
        else:
            ap.error("Either --voice-enc or --codec-ckpt is required when enrolling from --wav")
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
