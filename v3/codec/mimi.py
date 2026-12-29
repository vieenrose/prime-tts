# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Frozen open Kyutai Mimi (kyutai/mimi, 24 kHz <-> 512-d continuous latents at 12.5 Hz).

Weights: CC-BY-4.0, Kyutai (see ../THIRD_PARTY_NOTICES.md). Code: Apache-2.0 (Hugging Face transformers).
"""
import torch
from transformers import MimiModel

REPO = "kyutai/mimi"
H_DIM = 512
FRAME_RATE = 12.5
SAMPLE_RATE = 24000
FRAME_SAMPLES_24K = 1920


def load_mimi(device="cuda"):
    """Load frozen open kyutai/mimi encoder/decoder."""
    mimi = MimiModel.from_pretrained(REPO)
    mimi.eval().requires_grad_(False)
    return mimi.to(device)


@torch.inference_mode()
def encode_latents(mimi, wav24):
    """wav24: [B, 1, N] at 24 kHz (N multiple of 1920) -> [B, T, 512] continuous latents at 12.5 Hz."""
    return mimi.encoder(wav24).latents.transpose(1, 2)


@torch.inference_mode()
def decode_ref(mimi, wav24):
    """Upstream Mimi 32-codebook copy-synthesis ceiling: wav24 [B, 1, N] -> [B, 1, N] at 24 kHz."""
    codes = mimi.encode(wav24).audio_codes
    return mimi.decode(codes).audio_values
