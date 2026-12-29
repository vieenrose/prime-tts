# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""PrimeDec-16k: causal ConvNeXt (12.5 -> 50 -> 200 Hz) + 4-band MB-iSTFT head + PQMF synthesis,
plus LinearVAEBottleneck (512 -> 32, ~16.4k params) trained jointly on frozen kyutai/mimi latents.

PrimeDec has the exact same graph, parameter count (3,455,752) and streaming-state order (12 states)
as the Phase 0 skeleton (v3_phase0/gen_models.py).
Input is the 32-d bottleneck latent z at 12.5 Hz; output is 16 kHz audio, 1280 samples per frame.
`forward(z)` is the batch path; `forward(z, states)` streams and returns the new states.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

H_DIM, Z, SUBBANDS, N_FFT, HOP, PQMF_TAPS = 512, 32, 4, 80, 20, 62
FRAME_SAMPLES = 1280


class LinearVAEBottleneck(nn.Module):
    """Lightweight linear VAE bottleneck 512 -> 32 (~16.4k params) for frozen kyutai/mimi latents.

    Trained jointly with PrimeDec-16k; kept outside PrimeDec's ONNX graph so Phase 0 speed targets
    and the z=32 @ 12.5 Hz contract for Phase 2 (PrimeCALM / LSD) are preserved exactly.
    """

    def __init__(self, in_dim=H_DIM, z_dim=Z):
        super().__init__()
        self.register_buffer("h_mean", torch.zeros(in_dim))
        self.register_buffer("h_std", torch.ones(in_dim))
        self.proj = nn.Linear(in_dim, z_dim)
        self.logvar = nn.Parameter(torch.full((z_dim,), -3.0))
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def encode(self, h):
        """h: [B, 512, T] -> mu: [B, 32, T]. Deterministic latent for evaluation and Phase 2."""
        x = (h - self.h_mean[None, :, None]) / self.h_std[None, :, None].clamp(min=1e-5)
        return self.proj(x.transpose(1, 2)).transpose(1, 2)

    def forward(self, h, sample=True):
        """h: [B, 512, T] -> (z [B, 32, T], kl scalar)."""
        mu = self.encode(h)
        lv = self.logvar.clamp(-6.0, 2.0)
        if sample:
            z = mu + torch.exp(0.5 * lv)[None, :, None] * torch.randn_like(mu)
        else:
            z = mu
        kl = 0.5 * (mu.pow(2) + lv.exp()[None, :, None] - 1.0 - lv[None, :, None]).mean()
        return z, kl


def pqmf_synthesis(subbands=SUBBANDS, taps=PQMF_TAPS, cutoff=0.142, beta=9.0):
    """Cosine-modulated PQMF synthesis filters (MB-iSTFT-VITS design)."""
    n = np.arange(taps + 1) - 0.5 * taps
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.sin(np.pi * cutoff * n) / (np.pi * n)
    h[taps // 2] = cutoff
    h *= np.kaiser(taps + 1, beta)
    k = np.arange(subbands).reshape(-1, 1)
    i = np.arange(taps + 1) - taps / 2
    return (2 * h * np.cos((2 * k + 1) * (np.pi / (2 * subbands)) * i - (-1) ** k * np.pi / 4)).astype(np.float32)


def irfft_basis(n=N_FFT, hop=HOP):
    """[82, 80]: (re[0..40], im[0..40]) -> windowed time frame, overlap-add normalised."""
    bins = n // 2 + 1
    spec = np.concatenate([np.eye(bins), 1j * np.eye(bins)])
    frames = np.fft.irfft(spec, n=n, axis=1)
    w = np.hanning(n + 1)[:-1]
    cola = sum(np.roll(w ** 2, s) for s in range(0, n, hop))[0]
    return (frames * w / cola).astype(np.float32)


class Block(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.dw = nn.Conv1d(d, d, 7, groups=d)
        self.norm = nn.LayerNorm(d, eps=1e-5, bias=False)
        self.pw1 = nn.Linear(d, ff)
        self.pw2 = nn.Linear(ff, d)

    def forward(self, h, hist):
        ext = torch.cat([hist, h], dim=2)
        y = self.dw(ext).transpose(1, 2)
        y = self.pw2(F.silu(self.pw1(self.norm(y))))
        return h + y.transpose(1, 2), ext[:, :, -6:]


class Up(nn.Module):
    """x4 causal transposed convolution with one frame of history."""

    def __init__(self, ci, co):
        super().__init__()
        self.conv = nn.ConvTranspose1d(ci, co, 8, stride=4)

    def forward(self, h, hist):
        ext = torch.cat([hist, h], dim=2)
        y = self.conv(F.silu(ext))
        return y[:, :, 4:h.shape[2] * 4 + 4], ext[:, :, -1:]


class PrimeDec(nn.Module):
    def __init__(self, dims=(384, 192, 96), ffs=(1152, 768, 384), depths=(2, 2, 3)):
        super().__init__()
        self.dims, self.depths = dims, depths
        self.register_buffer("z_mean", torch.zeros(Z))
        self.register_buffer("z_std", torch.ones(Z))
        self.conv_in = nn.Conv1d(Z, dims[0], 7)
        self.stages = nn.ModuleList(
            nn.ModuleList(Block(d, ff) for _ in range(n)) for d, ff, n in zip(dims, ffs, depths))
        self.ups = nn.ModuleList(Up(dims[i], dims[i + 1]) for i in range(2))
        self.norm_out = nn.LayerNorm(dims[2], eps=1e-5, bias=False)
        self.head = nn.Linear(dims[2], SUBBANDS * (N_FFT + 2))
        self.register_buffer("irfft", torch.from_numpy(irfft_basis()), persistent=False)
        self.register_buffer("ola", torch.eye(N_FFT).reshape(N_FFT, 1, N_FFT), persistent=False)
        self.register_buffer("up_w", torch.full((SUBBANDS, 1, 1), float(SUBBANDS)), persistent=False)
        self.register_buffer("pqmf", torch.from_numpy(pqmf_synthesis()).reshape(1, SUBBANDS, -1), persistent=False)
        self.apply(self._init)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.view(SUBBANDS, N_FFT + 2)[:, :N_FFT // 2 + 1] = -5.0    # start near silence

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def state_shapes(self, batch=1):
        d0, d1, d2 = self.dims
        n0, n1, n2 = self.depths
        return ([(batch, Z, 6)] + [(batch, d0, 6)] * n0 + [(batch, d0, 1)] + [(batch, d1, 6)] * n1 +
                [(batch, d1, 1)] + [(batch, d2, 6)] * n2 + [(batch * SUBBANDS, 1, N_FFT - HOP), (batch, SUBBANDS, PQMF_TAPS)])

    def forward(self, z, states=None):
        streaming = states is not None
        if states is None:
            states = [z.new_zeros(s) for s in self.state_shapes(z.shape[0])]
        it, new = iter(states), []
        x = (z - self.z_mean[None, :, None]) / self.z_std[None, :, None]
        ext = torch.cat([next(it), x], dim=2)
        new.append(ext[:, :, -6:])
        h = self.conv_in(ext)
        for i, stage in enumerate(self.stages):
            for block in stage:
                h, s = block(h, next(it))
                new.append(s)
            if i < 2:
                h, s = self.ups[i](h, next(it))
                new.append(s)
        y = self.head(self.norm_out(h.transpose(1, 2)))                     # [B, 16T, 4*82]
        y = y.reshape(y.shape[0], -1, SUBBANDS, N_FFT + 2).transpose(1, 2)  # [B, 4, 16T, 82]
        y = y.reshape(-1, y.shape[2], N_FFT + 2)                            # [4B, 16T, 82]
        mag = torch.exp(torch.clamp(y[:, :, :N_FFT // 2 + 1], max=2.0))
        ph = y[:, :, N_FFT // 2 + 1:]
        frames = torch.cat([mag * torch.cos(ph), mag * torch.sin(ph)], dim=2) @ self.irfft
        ola = F.conv_transpose1d(frames.transpose(1, 2), self.ola, stride=HOP)   # [4B, 1, 320T+60]
        tail = next(it)
        keep = N_FFT - HOP
        ola = torch.cat([ola[:, :, :keep] + tail, ola[:, :, keep:]], dim=2)
        new.append(ola[:, :, -keep:])
        bands = ola[:, :, :-keep].reshape(-1, SUBBANDS, z.shape[2] * FRAME_SAMPLES // SUBBANDS)
        up = F.conv_transpose1d(bands, self.up_w, stride=SUBBANDS, groups=SUBBANDS, output_padding=SUBBANDS - 1)
        ext = torch.cat([next(it), up], dim=2)
        new.append(ext[:, :, -PQMF_TAPS:])
        wav = F.conv1d(ext, self.pqmf)[:, 0]                                # [B, 1280T]
        return (wav, new) if streaming else wav


def build(variant="base"):
    if variant == "base":
        return PrimeDec()
    if variant == "wide":   # ablation backup, ~4.5M
        return PrimeDec(dims=(448, 224, 112), ffs=(1344, 896, 448))
    raise ValueError(variant)


if __name__ == "__main__":
    bn = LinearVAEBottleneck()
    print("bottleneck", sum(p.numel() for p in bn.parameters()))
    for v in ("base", "wide"):
        m = build(v)
        print(v, sum(p.numel() for p in m.parameters()))
    m = build().eval()
    z = torch.randn(1, Z, 12)
    with torch.no_grad():
        full = m(z)
        for step in (1, 2, 3):
            st = [torch.zeros(s) for s in m.state_shapes()]
            out = []
            for i in range(0, 12, step):
                w, st = m(z[:, :, i:i + step], st)
                out.append(w)
            print(f"stream step={step} maxerr={float((torch.cat(out, 1) - full).abs().max()):.2e}")
