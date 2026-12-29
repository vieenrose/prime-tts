# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Streaming inference for PrimeCALM-16k + LSD flow-map head + PrimeDec-16k (PyTorch & ONNX).

Matches v3_phase0/runner.c exact streaming flow:
  1. Optional .pvoice speaker prompt prefix (up to PV=62 frames, x=0, z=z_prompt -> KV cache)
  2. Phone prefill (x=U[0..L-1], z=0 -> h_prefill, ptr_prefill, KV cache)
  3. Per 80 ms frame f=0..max_frames-1:
       - Sample z_f via `steps`-step LSD flow map starting from temp * N(0, I) conditioned on h_last
       - Read pointer action delta = argmax(ptr_last) in {0, 1, 2}
       - Update p = p + delta; if p >= L (and f >= min_frames), STOP (EOS)
       - Otherwise step backbone with x=U[p], z=z_f
  4. Decode z_0..z_{T-1} via stateful PrimeDec-16k ONNX -> 16 kHz PCM WAV.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from model import D_MODEL, HEAD_DIM, N_LAYERS, PV_MAX, Z_DIM, PrimeCALM, rope_cos_sin

HERE = Path(__file__).resolve().parent
for p in (HERE.parent / "codec", HERE.parent / "g2p", HERE / "codec_src", HERE / "g2p_src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def make_rope_np(start: int, n: int):
    half = HEAD_DIM // 2
    inv = np.power(10000.0, -np.arange(half, dtype=np.float32) / half)
    pos = np.arange(start, start + n, dtype=np.float32)[:, None]
    ang = pos * inv[None, :]
    c, s = np.cos(ang), np.sin(ang)
    return np.concatenate([c, c], axis=-1), np.concatenate([s, s], axis=-1)


def make_causal_mask_np(n: int, past: int):
    m = np.zeros((n, past + n), dtype=np.float32)
    for i in range(n):
        m[i, past + i + 1:] = -1e9
    return m


def decode_primedec_onnx(dec_sess: ort.InferenceSession, z: np.ndarray, step: int = 1) -> np.ndarray:
    """z: [T, 32] float32 -> wav [T * 1280] float32 via stateful primedec_16k.onnx."""
    z_in = z.T[None, :, :].astype(np.float32)  # [1, 32, T]
    state_inps = dec_sess.get_inputs()[1:]
    st = {inp.name: np.zeros(inp.shape, dtype=np.float32) for inp in state_inps}
    wavs = []
    T = z_in.shape[2]
    for i in range(0, T, step):
        out = dec_sess.run(None, {"z": z_in[:, :, i:i + step], **st})
        wavs.append(out[0])
        for j, inp in enumerate(state_inps):
            st[inp.name] = out[1 + j]
    return np.concatenate(wavs) if wavs else np.zeros(0, dtype=np.float32)


@torch.inference_mode()
def synthesize_torch(
    model: PrimeCALM,
    ids: np.ndarray,
    tone: np.ndarray,
    lang: np.ndarray,
    prompt_z: np.ndarray = None,
    steps: int = 2,
    temp: float = 0.7,
    max_frames: int = 250,
    seed: int = 1234,
    device: str = "cuda",
):
    """Streaming PyTorch synthesis -> dict(z [T, 32], ptr_path [T], eos: bool)."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    L = len(ids)
    t_ids = torch.from_numpy(ids.astype(np.int64)).to(device)
    t_tone = torch.from_numpy(tone.astype(np.int64)).to(device)
    t_lang = torch.from_numpy(lang.astype(np.int64)).to(device)
    U = model.phone_enc(t_ids, t_tone, t_lang)  # [L, D]

    kv = [torch.zeros(0, HEAD_DIM, device=device) for _ in range(2 * N_LAYERS)]
    pos = 0

    # 1. Optional speaker prompt prefix
    if prompt_z is not None and len(prompt_z) > 0:
        pz = torch.from_numpy(prompt_z[:PV_MAX].astype(np.float32)).to(device)
        P = pz.shape[0]
        cos, sin = rope_cos_sin(torch.arange(0, P, device=device))
        mask = torch.triu(torch.full((P, P), -1e9, device=device), diagonal=1)
        out = model.backbone.forward_step(torch.zeros(P, D_MODEL, device=device), pz, cos, sin, mask, *kv)
        kv = list(out[2:])
        pos = P

    # 2. Phone prefill
    P = kv[0].shape[0]
    cos, sin = rope_cos_sin(torch.arange(pos, pos + L, device=device))
    mask = torch.zeros(L, P + L, device=device)
    for i in range(L):
        mask[i, P + i + 1:] = -1e9
    out = model.backbone.forward_step(U, torch.zeros(L, Z_DIM, device=device), cos, sin, mask, *kv)
    h_last = out[0][-1:]       # [1, D]
    ptr_last = out[1][-1]      # [3]
    kv = list(out[2:])
    pos += L

    # 3. Frame-by-frame autoregressive LSD generation
    zs = []
    ptr_path = []
    p = 0
    stay = 0
    max_stay = 8
    eos = False
    for f in range(max_frames):
        z = temp * torch.randn((1, Z_DIM), generator=g, device=device)
        for s_i in range(steps):
            s0 = float(s_i) / steps
            s1 = float(s_i + 1) / steps
            st = torch.tensor([[s0, s1]], device=device, dtype=torch.float32)
            v = model.lsd(h_last, z, st)
            z = z + (s1 - s0) * v
        zs.append(z[0].cpu().numpy())
        ptr_path.append(p)

        delta = int(ptr_last.argmax().item())
        if delta == 0:
            stay += 1
            if stay >= max_stay:
                delta = 1
                stay = 0
        else:
            stay = 0
        p_next = p + delta
        if p_next >= L:
            eos = True
            break
        p = p_next
        if f + 1 < max_frames:
            P = kv[0].shape[0]
            cos, sin = rope_cos_sin(torch.tensor([pos], device=device))
            mask = torch.zeros(1, P + 1, device=device)
            out = model.backbone.forward_step(U[p:p + 1], z, cos, sin, mask, *kv)
            h_last = out[0]
            ptr_last = out[1][0]
            kv = list(out[2:])
            pos += 1

    return {"z": np.stack(zs, axis=0), "ptr_path": ptr_path, "eos": eos}


class OnnxTTS:
    def __init__(self, model_dir: Path, dec_onnx: Path, int8: bool = False, threads: int = 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.pe = ort.InferenceSession(str(model_dir / "phone_enc.onnx"), so, providers=["CPUExecutionProvider"])
        bb_file = "backbone.int8.onnx" if int8 else "backbone.onnx"
        self.bb = ort.InferenceSession(str(model_dir / bb_file), so, providers=["CPUExecutionProvider"])
        self.lsd = ort.InferenceSession(str(model_dir / "lsd.onnx"), so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(dec_onnx), so, providers=["CPUExecutionProvider"])

    def encode_pvoice(self, prompt_z: np.ndarray):
        """Run backbone on prompt_z [P, 32] (P <= PV_MAX) -> KV cache dict."""
        pz = prompt_z[:PV_MAX].astype(np.float32)
        P = len(pz)
        kv = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": np.zeros((0, HEAD_DIM), np.float32) for j in range(2 * N_LAYERS)}
        if P == 0:
            return kv, 0
        cos, sin = make_rope_np(0, P)
        mask = make_causal_mask_np(P, 0)
        out = self.bb.run(None, {
            "x": np.zeros((P, D_MODEL), np.float32), "z": pz,
            "cos": cos, "sin": sin, "mask": mask, **kv,
        })
        new_kv = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": out[2 + j] for j in range(2 * N_LAYERS)}
        return new_kv, P

    def synthesize(self, ids: np.ndarray, tone: np.ndarray, lang: np.ndarray,
                   prompt_z: np.ndarray = None, steps: int = 2, temp: float = 0.7,
                   max_frames: int = 250, seed: int = 1234):
        rng = np.random.default_rng(seed)
        L = len(ids)
        U = self.pe.run(None, {
            "ids": ids.astype(np.int64),
            "tone": tone.astype(np.int64),
            "lang": lang.astype(np.int64),
        })[0]

        if prompt_z is not None and len(prompt_z) > 0:
            kv, pos = self.encode_pvoice(prompt_z)
        else:
            kv = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": np.zeros((0, HEAD_DIM), np.float32) for j in range(2 * N_LAYERS)}
            pos = 0

        # Prefill
        cos, sin = make_rope_np(pos, L)
        mask = make_causal_mask_np(L, pos)
        out = self.bb.run(None, {
            "x": U, "z": np.zeros((L, Z_DIM), np.float32),
            "cos": cos, "sin": sin, "mask": mask, **kv,
        })
        h_last = out[0][-1:].astype(np.float32)
        ptr_last = out[1][-1]
        kv = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": out[2 + j] for j in range(2 * N_LAYERS)}
        pos += L

        zs, ptr_path, p, stay, max_stay, eos = [], [], 0, 0, 8, False
        for f in range(max_frames):
            z = (temp * rng.standard_normal((1, Z_DIM))).astype(np.float32)
            for s_i in range(steps):
                s0 = float(s_i) / steps
                s1 = float(s_i + 1) / steps
                st = np.array([[s0, s1]], dtype=np.float32)
                v = self.lsd.run(None, {"h": h_last, "z": z, "st": st})[0]
                z = z + (s1 - s0) * v
            zs.append(z[0])
            ptr_path.append(p)

            delta = int(np.argmax(ptr_last))
            if delta == 0:
                stay += 1
                if stay >= max_stay:
                    delta = 1
                    stay = 0
            else:
                stay = 0
            p_next = p + delta
            if p_next >= L:
                eos = True
                break
            p = p_next
            if f + 1 < max_frames:
                cos, sin = make_rope_np(pos, 1)
                mask = np.zeros((1, pos + 1), dtype=np.float32)
                out = self.bb.run(None, {
                    "x": U[p:p + 1], "z": z, "cos": cos, "sin": sin, "mask": mask, **kv,
                })
                h_last = out[0]
                ptr_last = out[1][0]
                kv = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": out[2 + j] for j in range(2 * N_LAYERS)}
                pos += 1

        z_arr = np.stack(zs, axis=0)
        wav = decode_primedec_onnx(self.dec, z_arr, step=1)
        return {"z": z_arr, "wav": wav, "ptr_path": ptr_path, "eos": eos}
