#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Export PrimeTTS v3 Voice Encoder (`kyutai/mimi` encoder + POSL v1.0 `LinearVAEBottleneck`) to ONNX.

Graph:
  Input:  wav24 [1, 1, N] float32 @ 24 kHz (N multiple of 1920, up to 62 * 1920 = 119040)
  Output: z     [1, T, 32] float32 @ 12.5 Hz (T = N / 1920)

Third-party attribution:
  The frozen encoder weights are derived from Kyutai Mimi (`kyutai/mimi`, CC-BY-4.0;
  Défossez et al., "Moshi: a speech-text foundation model for real-time dialogue", 2024).
  The `LinearVAEBottleneck` projection weights are licensed under POSL v1.0.
  Because the exported ONNX graph embeds frozen `kyutai/mimi` encoder weights, the resulting
  `voice_enc*.onnx` artifact must be distributed with CC-BY-4.0 attribution to Kyutai.

Usage:
  python3 v3/runtime/export_voice_enc.py \
      --codec-ckpt ~/primetts-v3-codec-runs/zhtw_v2/ema_final.pt \
      --out-dir ~/primetts-v3-hf-release/voice_enc \
      --test-wav ~/primetts-v3-codec-runs/zhtw_v2/eval/samples/eval_aishell3_00_gt.wav
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from transformers import MimiModel

HERE = Path(__file__).resolve().parent
V3_ROOT = HERE.parent
if str(V3_ROOT / "codec") not in sys.path:
    sys.path.insert(0, str(V3_ROOT / "codec"))

from primedec import LinearVAEBottleneck  # noqa: E402

MIMI_REPO = "kyutai/mimi"
MIMI_SR = 24000
MIMI_FRAME_SAMPLES = 1920


class VoiceEncoder(nn.Module):
    """Frozen kyutai/mimi 12.5 Hz encoder + trained LinearVAEBottleneck (512 -> 32)."""

    def __init__(self, mimi: MimiModel, bn: LinearVAEBottleneck):
        super().__init__()
        self.encoder = mimi.encoder
        self.encoder_transformer = mimi.encoder_transformer
        self.downsample = mimi.downsample
        self.bn = bn
        self.sliding_window = int(getattr(mimi.config, "sliding_window", 250))

    def forward(self, wav24: torch.Tensor) -> torch.Tensor:
        # wav24: [B, 1, N] where N is a multiple of 1920 -> [B, T, 32]
        h = self.encoder(wav24)  # [B, 512, 2*T]
        if hasattr(h, "latents"):
            h = h.latents
        else:
            x = h.transpose(1, 2)  # [B, S, 512], S = 2*T
            S = x.shape[1]
            idx = torch.arange(S, device=x.device)
            position_ids = idx.unsqueeze(0)
            row = idx[:, None]
            col = idx[None, :]
            allowed = (col <= row) & ((row - col) < self.sliding_window)
            zero = torch.zeros((), device=x.device, dtype=x.dtype)
            neg = torch.full((), -1e9, device=x.device, dtype=x.dtype)
            causal_mask = torch.where(allowed, zero, neg)[None, None, :, :]
            position_embeddings = self.encoder_transformer.rotary_emb(x, position_ids)
            for layer in self.encoder_transformer.layers:
                x = layer(
                    x,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    use_cache=False,
                    position_embeddings=position_embeddings,
                )[0]
            h = self.downsample(x.transpose(1, 2))  # [B, 512, T]
        mu = self.bn.encode(h)  # [B, 32, T]
        return mu.transpose(1, 2)  # [B, T, 32]


def clamp_ir_version(onnx_path: Path, max_ir: int = 9):
    model = onnx.load(str(onnx_path))
    if model.ir_version > max_ir:
        model.ir_version = max_ir
        onnx.save(model, str(onnx_path))


def load_test_wav24(wav_path: Path, max_frames: int = 40) -> np.ndarray:
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != MIMI_SR:
        g = gcd(MIMI_SR, sr)
        wav = resample_poly(wav, MIMI_SR // g, sr // g).astype(np.float32)
    max_n = max_frames * MIMI_FRAME_SAMPLES
    wav = wav[:max_n]
    n = (len(wav) // MIMI_FRAME_SAMPLES) * MIMI_FRAME_SAMPLES
    if n == 0:
        wav = np.pad(wav, (0, MIMI_FRAME_SAMPLES - len(wav)))
        n = MIMI_FRAME_SAMPLES
    return np.ascontiguousarray(wav[:n], dtype=np.float32)[None, None, :]


def verify_onnx(onnx_path: Path, ref_fn, test_inputs: list) -> dict:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    cos_list, mae_list, max_list, times_ms = [], [], [], []
    for wav24 in test_inputs:
        ref = ref_fn(wav24)
        t0 = time.perf_counter()
        got = sess.run(None, {"wav24": wav24})[0]
        dt = (time.perf_counter() - t0) * 1000.0
        assert got.shape == ref.shape, f"Shape mismatch: {got.shape} vs {ref.shape}"
        assert np.isfinite(got).all(), "Non-finite values in ONNX output"

        diff = np.abs(got - ref)
        a = ref.reshape(-1).astype(np.float64)
        b = got.reshape(-1).astype(np.float64)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        cos_list.append(cos)
        mae_list.append(float(diff.mean()))
        max_list.append(float(diff.max()))
        times_ms.append(dt)

    return {
        "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "min_cos": round(min(cos_list), 6),
        "mean_mae": round(float(np.mean(mae_list)), 6),
        "max_abs": round(max(max_list), 6),
        "mean_ms": round(float(np.mean(times_ms)), 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Export PrimeTTS v3 voice_enc ONNX (FP32 + INT8).")
    ap.add_argument("--codec-ckpt", type=Path, required=True, help="Phase 1A ema_final.pt checkpoint")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for voice_enc*.onnx")
    ap.add_argument("--test-wav", type=Path, default=None, help="Optional real WAV file for parity check")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version (default 17)")
    ap.add_argument(
        "--quant-ops",
        type=str,
        default="MatMul,Gemm,Conv",
        help="Comma-separated op types for dynamic INT8 quantization (default: MatMul,Gemm,Conv)",
    )
    ap.add_argument("--no-int8", action="store_true", help="Skip INT8 quantization")
    a = ap.parse_args()

    out_dir = a.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {MIMI_REPO} + bottleneck from {a.codec_ckpt}...")
    mimi = MimiModel.from_pretrained(MIMI_REPO)
    mimi.eval().requires_grad_(False)
    # Disable SDPA flash/math ambiguity for clean ONNX export
    if hasattr(mimi.config, "_attn_implementation"):
        mimi.config._attn_implementation = "eager"
    for mod in mimi.encoder_transformer.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = "eager"

    ck = torch.load(a.codec_ckpt.expanduser(), map_location="cpu", weights_only=True)
    bn = LinearVAEBottleneck()
    bn_sd = ck.get("ema_bn") or ck.get("bottleneck_ema") or ck.get("bottleneck")
    if bn_sd is None:
        raise KeyError(f"No bottleneck weights found in {a.codec_ckpt}")
    bn.load_state_dict(bn_sd)
    bn.eval().requires_grad_(False)

    model = VoiceEncoder(mimi, bn).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"VoiceEncoder params: {n_params:,}")

    dummy = torch.randn(1, 1, 25 * MIMI_FRAME_SAMPLES, dtype=torch.float32)
    fp32_path = out_dir / "voice_enc.onnx"
    print(f"Exporting FP32 ONNX to {fp32_path} (opset={a.opset})...")
    export_kwargs = dict(
        input_names=["wav24"],
        output_names=["z"],
        dynamic_axes={"wav24": {2: "num_samples"}, "z": {1: "num_frames"}},
        opset_version=a.opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, (dummy,), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy,), str(fp32_path), **export_kwargs)
    clamp_ir_version(fp32_path, max_ir=9)

    def ref_fn(wav24_np: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return model(torch.from_numpy(wav24_np)).numpy().astype(np.float32)

    rng = np.random.default_rng(42)
    test_inputs = [
        rng.standard_normal((1, 1, 10 * MIMI_FRAME_SAMPLES)).astype(np.float32) * 0.1,
        rng.standard_normal((1, 1, 35 * MIMI_FRAME_SAMPLES)).astype(np.float32) * 0.1,
        rng.standard_normal((1, 1, 62 * MIMI_FRAME_SAMPLES)).astype(np.float32) * 0.1,
    ]
    if a.test_wav and a.test_wav.expanduser().exists():
        test_inputs.append(load_test_wav24(a.test_wav.expanduser(), max_frames=50))

    fp32_stats = verify_onnx(fp32_path, ref_fn, test_inputs)
    print(f"FP32 verified: {fp32_stats}")

    if not a.no_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        op_types = [x.strip() for x in a.quant_ops.split(",") if x.strip()]
        int8_path = out_dir / "voice_enc.int8.onnx"
        print(f"Quantizing dynamic INT8 (ops={op_types}) -> {int8_path}...")
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            op_types_to_quantize=op_types,
            weight_type=QuantType.QUInt8,
        )
        clamp_ir_version(int8_path, max_ir=9)
        int8_stats = verify_onnx(int8_path, ref_fn, test_inputs)
        print(f"INT8 verified: {int8_stats}")


if __name__ == "__main__":
    main()
