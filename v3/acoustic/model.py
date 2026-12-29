# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""PrimeCALM-16k (primary) + LSD flow-map head matching the exact Phase 0 ONNX contract.

Components & parameter counts (matching v3_phase0/gen_models.py):
  - PhoneEnc  (~1.27M): ids [n], tone [n], lang [n] -> u [n, 448]
  - Backbone (~22.96M): 8-layer causal transformer, d=448, heads=7, HEAD=64, ffn=1792, MQA KV cache, RoPE
  - LSDHead   (~1.91M): 4-block residual MLP (hidden=512, inner=384), sinusoidal (s, t) embedding -> v [..., 32]
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 448
N_HEADS = 7
HEAD_DIM = 64
FFN_DIM = 1792
N_LAYERS = 8
Z_DIM = 32
N_SYMBOLS = 128
N_TONES = 8
N_LANGS = 2
PV_MAX = 62


def rope_cos_sin(positions: torch.Tensor, head_dim: int = HEAD_DIM):
    """positions: [...] int/float -> cos, sin [..., head_dim], matching runner.c & gen_models.py."""
    half = head_dim // 2
    inv = torch.pow(10000.0, -torch.arange(half, device=positions.device, dtype=torch.float32) / half)
    ang = positions.float().unsqueeze(-1) * inv
    c = torch.cos(ang)
    s = torch.sin(ang)
    return torch.cat([c, c], dim=-1), torch.cat([s, s], dim=-1)


def apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = t.shape[-1] // 2
    rot = torch.cat([-t[..., half:], t[..., :half]], dim=-1)
    return t * cos + rot * sin


class PhoneEnc(nn.Module):
    def __init__(self, d: int = D_MODEL, n_symbols: int = N_SYMBOLS, n_tones: int = N_TONES, n_langs: int = N_LANGS):
        super().__init__()
        self.d = d
        self.emb_id = nn.Embedding(n_symbols, d)
        self.emb_tone = nn.Embedding(n_tones, d)
        self.emb_lang = nn.Embedding(n_langs, d)
        self.conv1 = nn.Conv1d(d, d, 3, padding=1)
        self.conv2 = nn.Conv1d(d, d, 3, padding=1)
        self._init()

    def _init(self):
        nn.init.normal_(self.emb_id.weight, std=0.02)
        nn.init.normal_(self.emb_tone.weight, std=0.02)
        nn.init.normal_(self.emb_lang.weight, std=0.02)
        for c in (self.conv1, self.conv2):
            nn.init.normal_(c.weight, std=0.02)
            nn.init.zeros_(c.bias)

    def forward(self, ids: torch.Tensor, tone: torch.Tensor, lang: torch.Tensor, mask: torch.Tensor = None):
        """ids/tone/lang: [B, n] or [n] -> [B, n, d] or [n, d]."""
        unbatched = ids.ndim == 1
        if unbatched:
            ids, tone, lang = ids.unsqueeze(0), tone.unsqueeze(0), lang.unsqueeze(0)
        h = self.emb_id(ids) + self.emb_tone(tone) + self.emb_lang(lang)   # [B, n, d]
        h = h.transpose(1, 2)                                              # [B, d, n]
        if mask is not None:
            m = mask.unsqueeze(1).to(h.dtype)
            h = h * m
            h = (h + F.silu(self.conv1(h))) * m
            h = (h + F.silu(self.conv2(h))) * m
        else:
            h = h + F.silu(self.conv1(h))
            h = h + F.silu(self.conv2(h))
        h = h.transpose(1, 2)
        return h.squeeze(0) if unbatched else h


class TransformerBlock(nn.Module):
    def __init__(self, d: int = D_MODEL, heads: int = N_HEADS, head_dim: int = HEAD_DIM, ffn: int = FFN_DIM):
        super().__init__()
        assert heads * head_dim == d
        self.d, self.heads, self.head_dim = d, heads, head_dim
        self.ln1 = nn.LayerNorm(d, eps=1e-5, bias=False)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, head_dim, bias=False)
        self.wv = nn.Linear(d, head_dim, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d, eps=1e-5, bias=False)
        self.w1 = nn.Linear(d, ffn, bias=False)
        self.w3 = nn.Linear(d, ffn, bias=False)
        self.w2 = nn.Linear(ffn, d, bias=False)

    def forward_train(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """h: [B, T, d], cos/sin: [1, 1, T, head_dim]."""
        B, T, _ = h.shape
        a = self.ln1(h)
        q = self.wq(a).view(B, T, self.heads, self.head_dim).transpose(1, 2)       # [B, H, T, 64]
        k = self.wk(a).unsqueeze(1)                                                # [B, 1, T, 64]
        v = self.wv(a).unsqueeze(1)                                                # [B, 1, T, 64]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k_exp = k.expand(B, self.heads, T, self.head_dim)
        v_exp = v.expand(B, self.heads, T, self.head_dim)
        o = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)        # [B, H, T, 64]
        o = o.transpose(1, 2).reshape(B, T, self.d)
        h = h + self.wo(o)
        a = self.ln2(h)
        h = h + self.w2(F.silu(self.w1(a)) * self.w3(a))
        return h

    def forward_step(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                     mask: torch.Tensor, pk: torch.Tensor, pv: torch.Tensor):
        """Unbatched streaming / ONNX path: h [n, d], cos/sin [n, 64], mask [n, S], pk/pv [P, 64]."""
        n = h.shape[0]
        a = self.ln1(h)
        q = self.wq(a).reshape(n, self.heads, self.head_dim)                       # [n, H, 64]
        q = apply_rope(q, cos.unsqueeze(1), sin.unsqueeze(1)).transpose(0, 1)      # [H, n, 64]
        k = apply_rope(self.wk(a), cos, sin)                                       # [n, 64]
        v = self.wv(a)                                                             # [n, 64]
        K = torch.cat([pk, k], dim=0)                                              # [S, 64]
        V = torch.cat([pv, v], dim=0)                                              # [S, 64]
        att = torch.matmul(q, K.transpose(0, 1)) * (1.0 / math.sqrt(self.head_dim)) + mask
        att = F.softmax(att, dim=-1)
        o = torch.matmul(att, V).transpose(0, 1).reshape(n, self.d)
        h = h + self.wo(o)
        a = self.ln2(h)
        h = h + self.w2(F.silu(self.w1(a)) * self.w3(a))
        return h, K, V


class Backbone(nn.Module):
    def __init__(self, d: int = D_MODEL, heads: int = N_HEADS, head_dim: int = HEAD_DIM,
                 ffn: int = FFN_DIM, n_layers: int = N_LAYERS, z_dim: int = Z_DIM):
        super().__init__()
        self.d, self.heads, self.head_dim, self.n_layers, self.z_dim = d, heads, head_dim, n_layers, z_dim
        self.z_proj = nn.Linear(z_dim, d, bias=False)
        self.layers = nn.ModuleList([TransformerBlock(d, heads, head_dim, ffn) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d, eps=1e-5, bias=False)
        self.ptr_head = nn.Linear(d, 3, bias=True)
        self._init()

    def _init(self):
        nn.init.normal_(self.z_proj.weight, std=0.02)
        scale = 1.0 / math.sqrt(2 * self.n_layers)
        for blk in self.layers:
            for lin in (blk.wq, blk.wk, blk.wv, blk.w1, blk.w3):
                nn.init.normal_(lin.weight, std=0.02)
            for lin in (blk.wo, blk.w2):
                nn.init.normal_(lin.weight, std=0.02 * scale)
        nn.init.normal_(self.ptr_head.weight, std=0.02)
        nn.init.zeros_(self.ptr_head.bias)

    def forward_train(self, x: torch.Tensor, z: torch.Tensor):
        """Batched causal training path: x [B, T, d], z [B, T, 32] -> h [B, T, d], ptr [B, T, 3]."""
        T = x.shape[1]
        pos = torch.arange(T, device=x.device)
        cos, sin = rope_cos_sin(pos, self.head_dim)
        cos = cos.view(1, 1, T, self.head_dim).to(x.dtype)
        sin = sin.view(1, 1, T, self.head_dim).to(x.dtype)
        h = x + self.z_proj(z)
        for blk in self.layers:
            h = blk.forward_train(h, cos, sin)
        h = self.ln_f(h)
        return h, self.ptr_head(h)

    def forward_step(self, x: torch.Tensor, z: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                     mask: torch.Tensor, *past_kv):
        """Unbatched streaming / ONNX path matching v3_phase0/gen_models.py exactly."""
        h = x + self.z_proj(z)
        present = []
        for i, blk in enumerate(self.layers):
            h, K, V = blk.forward_step(h, cos, sin, mask, past_kv[2 * i], past_kv[2 * i + 1])
            present.append(K)
            present.append(V)
        h = self.ln_f(h)
        ptr = self.ptr_head(h)
        return (h, ptr, *present)


class LSDBlock(nn.Module):
    def __init__(self, hidden: int = 512, inner: int = 384):
        super().__init__()
        self.ln = nn.LayerNorm(hidden, eps=1e-5, bias=False)
        self.fc1 = nn.Linear(hidden, inner, bias=True)
        self.fc2 = nn.Linear(inner, hidden, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.ln(x))))


class LSDHead(nn.Module):
    def __init__(self, d: int = D_MODEL, z_dim: int = Z_DIM, hidden: int = 512, inner: int = 384, n_blocks: int = 4):
        super().__init__()
        self.d, self.z_dim, self.hidden = d, z_dim, hidden
        freqs = np.exp(np.linspace(0.0, np.log(1000.0), 32)).astype(np.float32)
        self.register_buffer("freqs", torch.from_numpy(freqs), persistent=False)
        self.in_z = nn.Linear(z_dim, hidden, bias=True)
        self.in_h = nn.Linear(d, hidden, bias=True)
        self.in_st = nn.Linear(128, hidden, bias=True)
        self.blocks = nn.ModuleList([LSDBlock(hidden, inner) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(hidden, eps=1e-5, bias=False)
        self.out = nn.Linear(hidden, z_dim, bias=True)
        self._init()

    def _init(self):
        for m in (self.in_z, self.in_h, self.in_st):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        for blk in self.blocks:
            nn.init.normal_(blk.fc1.weight, std=0.02)
            nn.init.zeros_(blk.fc1.bias)
            nn.init.normal_(blk.fc2.weight, std=0.01)
            nn.init.zeros_(blk.fc2.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: torch.Tensor, z: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        """h: [..., d], z: [..., 32], st: [..., 2] -> v: [..., 32]."""
        a = st.unsqueeze(-1) * self.freqs.to(st.dtype)                              # [..., 2, 32]
        emb = torch.cat([torch.sin(a), torch.cos(a)], dim=-1).reshape(*st.shape[:-1], 128)
        x = self.in_z(z) + self.in_h(h) + self.in_st(emb)
        for blk in self.blocks:
            x = blk(x)
        return self.out(self.ln_out(x))


class PrimeCALM(nn.Module):
    def __init__(self, d: int = D_MODEL, heads: int = N_HEADS, ffn: int = FFN_DIM, n_layers: int = N_LAYERS):
        super().__init__()
        self.phone_enc = PhoneEnc(d=d)
        self.backbone = Backbone(d=d, heads=heads, ffn=ffn, n_layers=n_layers)
        self.lsd = LSDHead(d=d)

    def param_counts(self):
        return {
            "phone_enc": sum(p.numel() for p in self.phone_enc.parameters()),
            "backbone": sum(p.numel() for p in self.backbone.parameters()),
            "lsd": sum(p.numel() for p in self.lsd.parameters()),
            "total": sum(p.numel() for p in self.parameters()),
        }


if __name__ == "__main__":
    m = PrimeCALM().eval()
    print("params:", m.param_counts())
    # Verify train vs streaming step parity
    torch.manual_seed(0)
    ids = torch.randint(0, 88, (12,))
    tone = torch.randint(0, 6, (12,))
    lang = torch.randint(0, 2, (12,))
    u = m.phone_enc(ids, tone, lang)  # [12, 448]
    pv = torch.randn(10, Z_DIM)
    z_aud = torch.randn(5, Z_DIM)
    x_full = torch.cat([torch.zeros(10, D_MODEL), u, u[:5]], dim=0)
    z_full = torch.cat([pv, torch.zeros(12, Z_DIM), z_aud], dim=0)
    with torch.no_grad():
        h_tr, ptr_tr = m.backbone.forward_train(x_full.unsqueeze(0), z_full.unsqueeze(0))
        h_tr, ptr_tr = h_tr[0], ptr_tr[0]
        # Streaming: prompt -> prefill -> 5 single steps
        kv = [torch.zeros(0, HEAD_DIM) for _ in range(2 * N_LAYERS)]
        pos = 0
        hs, ptrs = [], []
        for seg_x, seg_z in [(torch.zeros(10, D_MODEL), pv), (u, torch.zeros(12, Z_DIM))] + [
            (u[i:i + 1], z_aud[i:i + 1]) for i in range(5)
        ]:
            n = seg_x.shape[0]
            P = kv[0].shape[0]
            cos, sin = rope_cos_sin(torch.arange(pos, pos + n))
            mask = torch.zeros(n, P + n)
            for i in range(n):
                mask[i, P + i + 1:] = -1e9
            out = m.backbone.forward_step(seg_x, seg_z, cos, sin, mask, *kv)
            hs.append(out[0])
            ptrs.append(out[1])
            kv = list(out[2:])
            pos += n
        h_st = torch.cat(hs, dim=0)
        ptr_st = torch.cat(ptrs, dim=0)
    print(f"train_vs_stream h_err={(h_tr - h_st).abs().max().item():.2e} ptr_err={(ptr_tr - ptr_st).abs().max().item():.2e}")
