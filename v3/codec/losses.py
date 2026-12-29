# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Reconstruction losses and discriminators (MPD, MSD, MRD), HiFi-GAN / Vocos recipe at 16 kHz."""
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm, weight_norm
from torchaudio.functional import melscale_fbanks

SR = 16000


def stft_mag(x, n_fft, hop):
    w = torch.hann_window(n_fft, device=x.device)
    s = torch.stft(x.float(), n_fft, hop, n_fft, w, return_complex=True)
    return torch.sqrt(s.real ** 2 + s.imag ** 2 + 1e-7)


class ReconLoss(nn.Module):
    """Multi-resolution STFT (spectral convergence + log magnitude) and multi-resolution log-mel L1."""

    RES = ((512, 128), (1024, 256), (2048, 512), (256, 64))
    MELS = ((512, 128, 64), (1024, 256, 80), (2048, 512, 128))

    def __init__(self):
        super().__init__()
        for n_fft, _, n_mels in self.MELS:
            fb = melscale_fbanks(n_fft // 2 + 1, 0.0, SR / 2, n_mels, SR, norm="slaney", mel_scale="slaney")
            self.register_buffer(f"fb{n_fft}", fb)

    def forward(self, y_hat, y):
        stft = 0.0
        for n_fft, hop in self.RES:
            a, b = stft_mag(y_hat, n_fft, hop), stft_mag(y, n_fft, hop)
            stft = stft + torch.linalg.norm(b - a) / torch.linalg.norm(b).clamp(min=1e-4) + F.l1_loss(a.log(), b.log())
        mel = 0.0
        for n_fft, hop, _ in self.MELS:
            fb = getattr(self, f"fb{n_fft}")
            a = (stft_mag(y_hat, n_fft, hop).transpose(1, 2) @ fb).clamp(min=1e-5).log()
            b = (stft_mag(y, n_fft, hop).transpose(1, 2) @ fb).clamp(min=1e-5).log()
            mel = mel + F.l1_loss(a, b)
        return stft / len(self.RES), mel / len(self.MELS)


def _run(convs, post, x):
    feats = []
    for c in convs:
        x = F.leaky_relu(c(x), 0.1)
        feats.append(x)
    x = post(x)
    feats.append(x)
    return x, feats


class PeriodD(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        ch = (1, 32, 128, 512, 1024)
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv2d(ch[i], ch[i + 1], (5, 1), (3, 1), (2, 0))) for i in range(4))
        self.convs.append(weight_norm(nn.Conv2d(1024, 1024, (5, 1), 1, (2, 0))))
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, (1, 0)))

    def forward(self, x):
        pad = (-x.shape[-1]) % self.period
        x = F.pad(x[:, None], (0, pad), "reflect")
        return _run(self.convs, self.post, x.reshape(x.shape[0], 1, -1, self.period))


class ScaleD(nn.Module):
    def __init__(self, norm):
        super().__init__()
        spec = ((1, 128, 15, 1, 1, 7), (128, 128, 41, 2, 4, 20), (128, 256, 41, 2, 16, 20),
                (256, 512, 41, 4, 16, 20), (512, 1024, 41, 4, 16, 20), (1024, 1024, 41, 1, 16, 20),
                (1024, 1024, 5, 1, 1, 2))
        self.convs = nn.ModuleList(norm(nn.Conv1d(i, o, k, s, p, groups=g)) for i, o, k, s, g, p in spec)
        self.post = norm(nn.Conv1d(1024, 1, 3, 1, 1))

    def forward(self, x):
        return _run(self.convs, self.post, x)


class ResolutionD(nn.Module):
    def __init__(self, n_fft, hop):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.convs = nn.ModuleList([weight_norm(nn.Conv2d(1, 32, (3, 9), 1, (1, 4)))] + [
            weight_norm(nn.Conv2d(32, 32, (3, 9), (1, 2), (1, 4))) for _ in range(3)] + [
            weight_norm(nn.Conv2d(32, 32, (3, 3), 1, 1))])
        self.post = weight_norm(nn.Conv2d(32, 1, (3, 3), 1, 1))

    def forward(self, x):
        return _run(self.convs, self.post, stft_mag(x, self.n_fft, self.hop).transpose(1, 2)[:, None])


class Discriminators(nn.Module):
    """Vocos / BigVGAN discriminator suite: MPD (5 periods) + MRD (3 STFT resolutions)."""

    def __init__(self):
        super().__init__()
        self.mpd = nn.ModuleList(PeriodD(p) for p in (2, 3, 5, 7, 11))
        self.mrd = nn.ModuleList(ResolutionD(n, h) for n, h in ((1024, 256), (2048, 512), (512, 128)))

    def forward(self, x):
        """x: [B, T] -> list of (logits, feature maps)."""
        return [d(x) for d in self.mpd] + [d(x) for d in self.mrd]


def d_loss(real, fake):
    return sum(((1 - r) ** 2).mean() + (f ** 2).mean() for (r, _), (f, _) in zip(real, fake)) / len(real)


def g_loss(real, fake):
    adv = sum(((1 - f) ** 2).mean() for f, _ in fake) / len(fake)
    fm = sum(sum(F.l1_loss(a, b.detach()) for a, b in zip(ff, rf)) / len(ff)
             for (_, rf), (_, ff) in zip(real, fake)) / len(fake)
    return adv, fm
