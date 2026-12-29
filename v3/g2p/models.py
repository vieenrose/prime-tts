"""Network definitions and ONNX export (training side only; never imported at inference)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, k, dilation=1, separable=False):
        super().__init__()
        pad = (k - 1) // 2 * dilation
        self.norm = nn.LayerNorm(d)
        if separable:
            self.conv = nn.Sequential(nn.Conv1d(d, d, k, padding=pad, dilation=dilation, groups=d),
                                      nn.Conv1d(d, d, 1))
        else:
            self.conv = nn.Conv1d(d, d, k, padding=pad, dilation=dilation)

    def forward(self, x, mask):                     # x (B, T, d), mask (B, T, 1)
        y = self.conv((self.norm(x) * mask).transpose(1, 2)).transpose(1, 2)
        return (x + F.gelu(y)) * mask


class PolyNet(nn.Module):
    """Dilated Conv1D over characters -> logits over all readings."""

    def __init__(self, vocab, labels, emb=128, d=192, layers=10, drop=0.0):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.proj = nn.Linear(emb, d)
        self.blocks = nn.ModuleList(Block(d, 3, 2 ** (i % 5)) for i in range(layers))
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(d, labels)

    def forward(self, ids):
        mask = (ids > 0).float().unsqueeze(-1)
        x = self.proj(self.emb(ids)) * mask
        for b in self.blocks:
            x = b(self.drop(x), mask)
        return self.head(x)


class OovNet(nn.Module):
    """Letters -> CTC over ARPABET-with-stress, two output frames per letter, one forward pass."""

    def __init__(self, letters, phones, d=160, pre=5, post=9, drop=0.0):
        super().__init__()
        self.emb = nn.Embedding(letters, d, padding_idx=0)
        self.pre = nn.ModuleList(Block(d, 5, separable=True) for _ in range(pre))
        self.up = nn.Linear(d, 2 * d)
        self.post = nn.ModuleList(Block(d, 5, 1 + i % 2, separable=True) for i in range(post))
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(d, phones)

    def forward(self, ids):
        mask = (ids > 0).float().unsqueeze(-1)
        x = self.emb(ids) * mask
        for b in self.pre:
            x = b(x, mask)
        B, T, d = x.shape
        x = self.up(self.drop(x)).reshape(B, -1, d)
        mask = mask.repeat_interleave(2, dim=1)
        for b in self.post:
            x = b(x, mask)
        return self.head(self.drop(x))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def export(model, out_dir, name, vocab):
    """fp32 and dynamic int8 ONNX."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    model = model.cpu().eval()
    fp32, int8 = f"{out_dir}/{name}_fp32.onnx", f"{out_dir}/{name}_int8.onnx"
    ids = torch.randint(1, vocab, (1, 13))
    torch.onnx.export(model, (ids,), fp32, input_names=["ids"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"ids": {0: "b", 1: "t"}, "logits": {0: "b", 1: "u"}}, dynamo=False)
    quantize_dynamic(fp32, int8, weight_type=QuantType.QUInt8, per_channel=True)
