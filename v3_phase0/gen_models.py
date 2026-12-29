#!/usr/bin/env python3
"""PrimeTTS v3 (PrimeCALM-16k) untrained skeleton: exact-shape ONNX graphs with random weights.

numpy + onnx only (no torch). Writes into <out>/:
    g2p.onnx        prime_g2p_tw polyphone disambiguator (dilated Conv1D, d=192)
    phone_enc.onnx  phone/tone/lang embedding + 2-conv prenet (runs once per text chunk)
    backbone.onnx   8-layer causal transformer, MQA KV cache, pointer head (prefill AND step)
    lsd.onnx        LSD flow-map head (4-block residual MLP, z=32)
    dec.onnx        PrimeDec-16k causal ConvNeXt + 4-band MB-iSTFT + PQMF, stateful
    params.json     trainable parameter counts
Usage: gen_models.py OUT [--d 448] [--heads 7] [--ffn 1792]
"""
import argparse
import json
import os

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper, numpy_helper

HEAD = 64
Z = 32
N_LAYERS = 8
N_SYMBOLS = 128
G2P_D, G2P_VOCAB, G2P_LABELS = 192, 4096, 1305
F32, I64 = T.FLOAT, T.INT64


class G:
    """Tiny ONNX graph builder."""

    def __init__(self, name, seed):
        self.name, self.nodes, self.inits, self.inputs, self.outputs = name, [], [], [], []
        self.n = 0
        self.params = 0
        self.rng = np.random.default_rng(seed)
        self.consts = {}

    def _new(self, hint):
        self.n += 1
        return f"{hint}_{self.n}"

    def op(self, op, *inputs, out=None, **attr):
        out = out or self._new(op.lower())
        self.nodes.append(helper.make_node(op, list(inputs), [out], name=self._new("n"), **attr))
        return out

    def const(self, value, dtype=None):
        a = np.asarray(value, dtype=dtype)
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in self.consts:
            name = self._new("c")
            self.inits.append(numpy_helper.from_array(a, name))
            self.consts[key] = name
        return self.consts[key]

    def ints(self, *v):
        return self.const(np.array(v, dtype=np.int64))

    def weight(self, shape, std):
        a = (self.rng.standard_normal(shape) * std).astype(np.float32)
        self.params += a.size
        name = self._new("w")
        self.inits.append(numpy_helper.from_array(a, name))
        return name

    def fill(self, shape, v):
        self.params += int(np.prod(shape))
        name = self._new("w")
        self.inits.append(numpy_helper.from_array(np.full(shape, v, np.float32), name))
        return name

    def inp(self, name, dtype, shape):
        self.inputs.append(helper.make_tensor_value_info(name, dtype, shape))
        return name

    def out(self, value, name, shape, dtype=F32):
        self.op("Identity", value, out=name)
        self.outputs.append(helper.make_tensor_value_info(name, dtype, shape))

    # --- composite layers
    def linear(self, x, i, o, bias=True, gain=1.0):
        y = self.op("MatMul", x, self.weight((i, o), gain / np.sqrt(i)))
        return self.op("Add", y, self.fill((o,), 0.0)) if bias else y

    def ln(self, x, d):
        return self.op("LayerNormalization", x, self.fill((d,), 1.0), axis=-1, epsilon=1e-5)

    def silu(self, x):
        return self.op("Mul", x, self.op("Sigmoid", x))

    def slice(self, x, start, end, axis):
        return self.op("Slice", x, self.ints(start), self.ints(end), self.ints(axis))

    def conv(self, x, ci, co, k, dilation=1, group=1, pad=0, gain=1.0):
        w = self.weight((co, ci // group, k), gain / np.sqrt(ci // group * k))
        return self.op("Conv", x, w, self.fill((co,), 0.0), dilations=[dilation], group=group,
                       pads=[pad, pad])

    def save(self, path):
        graph = helper.make_graph(self.nodes, self.name, self.inputs, self.outputs, self.inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        onnx.save(model, path)
        return self.params


def build_g2p(path):
    g = G("g2p", 1)
    ids = g.inp("ids", I64, [1, "L"])
    pos = g.inp("pos", I64, ["P"])
    emb = g.weight((G2P_VOCAB, G2P_D), 0.3)
    h = g.op("Transpose", g.op("Gather", emb, ids, axis=0), perm=[0, 2, 1])
    for dil in (1, 2, 4, 8, 16) * 2:
        y = g.conv(h, G2P_D, G2P_D, 3, dilation=dil, pad=dil)
        h = g.op("Add", h, g.op("Mul", g.silu(y), g.const(0.3, np.float32)))
    h = g.op("Squeeze", g.op("Transpose", h, perm=[0, 2, 1]), g.ints(0))
    h = g.op("Gather", h, pos, axis=0)
    g.out(g.linear(g.ln(h, G2P_D), G2P_D, G2P_LABELS), "logits", ["P", G2P_LABELS])
    return g.save(path)


def build_phone_enc(path, d):
    g = G("phone_enc", 2)
    ids, tone, lang = (g.inp(n, I64, ["n"]) for n in ("ids", "tone", "lang"))
    h = g.op("Gather", g.weight((N_SYMBOLS, d), 0.5), ids, axis=0)
    h = g.op("Add", h, g.op("Gather", g.weight((8, d), 0.2), tone, axis=0))
    h = g.op("Add", h, g.op("Gather", g.weight((2, d), 0.2), lang, axis=0))
    h = g.op("Unsqueeze", g.op("Transpose", h, perm=[1, 0]), g.ints(0))
    for _ in range(2):
        h = g.op("Add", h, g.silu(g.conv(h, d, d, 3, pad=1, gain=0.5)))
    h = g.op("Transpose", g.op("Squeeze", h, g.ints(0)), perm=[1, 0])
    g.out(h, "u", ["n", d])
    return g.save(path)


def build_backbone(path, d, heads, ffn):
    assert heads * HEAD == d
    g = G("backbone", 3)
    x = g.inp("x", F32, ["n", d])
    z = g.inp("z", F32, ["n", Z])
    cos = g.inp("cos", F32, ["n", HEAD])
    sin = g.inp("sin", F32, ["n", HEAD])
    mask = g.inp("mask", F32, ["n", "S"])
    past = [(g.inp(f"pk{i}", F32, ["P", HEAD]), g.inp(f"pv{i}", F32, ["P", HEAD])) for i in range(N_LAYERS)]
    h = g.op("Add", x, g.linear(z, Z, d, bias=False))
    cos1 = g.op("Unsqueeze", cos, g.ints(1))
    sin1 = g.op("Unsqueeze", sin, g.ints(1))

    def rope(t, c, s, axis):
        rot = g.op("Concat", g.op("Neg", g.slice(t, HEAD // 2, HEAD, axis)), g.slice(t, 0, HEAD // 2, axis), axis=axis)
        return g.op("Add", g.op("Mul", t, c), g.op("Mul", rot, s))

    present = []
    for i in range(N_LAYERS):
        a = g.ln(h, d)
        q = g.linear(a, d, d, bias=False)
        q = g.op("Reshape", q, g.ints(0, heads, HEAD))
        q = g.op("Transpose", rope(q, cos1, sin1, 2), perm=[1, 0, 2])          # [H,n,64]
        k = rope(g.linear(a, d, HEAD, bias=False), cos, sin, 1)                # [n,64]
        v = g.linear(a, d, HEAD, bias=False)
        K = g.op("Concat", past[i][0], k, axis=0)
        V = g.op("Concat", past[i][1], v, axis=0)
        present.append((K, V))
        att = g.op("MatMul", q, g.op("Transpose", K, perm=[1, 0]))             # [H,n,S]
        att = g.op("Add", g.op("Mul", att, g.const(1 / np.sqrt(HEAD), np.float32)), mask)
        att = g.op("Softmax", att, axis=-1)
        o = g.op("Transpose", g.op("MatMul", att, V), perm=[1, 0, 2])
        o = g.op("Reshape", o, g.ints(0, d))
        h = g.op("Add", h, g.linear(o, d, d, bias=False, gain=0.3))
        a = g.ln(h, d)
        y = g.op("Mul", g.silu(g.linear(a, d, ffn, bias=False)), g.linear(a, d, ffn, bias=False))
        h = g.op("Add", h, g.linear(y, ffn, d, bias=False, gain=0.3))
    h = g.ln(h, d)
    g.out(h, "h", ["n", d])
    g.out(g.linear(h, d, 3), "ptr", ["n", 3])
    for i, (K, V) in enumerate(present):
        g.out(K, f"nk{i}", ["S", HEAD])
        g.out(V, f"nv{i}", ["S", HEAD])
    return g.save(path)


def build_lsd(path, d, hidden=512, inner=384):
    g = G("lsd", 4)
    h = g.inp("h", F32, [1, d])
    z = g.inp("z", F32, [1, Z])
    st = g.inp("st", F32, [1, 2])          # (s, t) flow-map endpoints
    freqs = (np.exp(np.linspace(0, np.log(1000.0), 32))).astype(np.float32)
    a = g.op("Mul", g.op("Unsqueeze", st, g.ints(2)), g.const(freqs.reshape(1, 1, 32)))
    emb = g.op("Reshape", g.op("Concat", g.op("Sin", a), g.op("Cos", a), axis=2), g.ints(1, 128))
    x = g.op("Add", g.linear(z, Z, hidden), g.linear(h, d, hidden, gain=0.5))
    x = g.op("Add", x, g.linear(emb, 128, hidden, gain=0.3))
    for _ in range(4):
        y = g.silu(g.linear(g.ln(x, hidden), hidden, inner))
        x = g.op("Add", x, g.linear(y, inner, hidden, gain=0.3))
    g.out(g.linear(g.ln(x, hidden), hidden, Z), "v", [1, Z])
    return g.save(path)


def pqmf_synthesis(subbands=4, taps=62, cutoff=0.142, beta=9.0):
    """Cosine-modulated PQMF synthesis filters, same design as MB-iSTFT-VITS."""
    omega = np.pi * cutoff
    n = np.arange(taps + 1) - 0.5 * taps
    with np.errstate(invalid="ignore", divide="ignore"):
        h = np.sin(omega * n) / (np.pi * n)
    h[taps // 2] = cutoff
    h *= np.kaiser(taps + 1, beta)
    k = np.arange(subbands).reshape(-1, 1)
    i = np.arange(taps + 1) - taps / 2
    return (2 * h * np.cos((2 * k + 1) * (np.pi / (2 * subbands)) * i - (-1) ** k * np.pi / 4)).astype(np.float32)


def irfft_basis(n=80, hop=20):
    """[82, 80] matrix: (re[0..40], im[0..40]) -> windowed time frame, COLA-normalised."""
    spec = np.concatenate([np.eye(41), 1j * np.eye(41)])
    frames = np.fft.irfft(spec, n=n, axis=1)
    w = np.hanning(n + 1)[:-1]
    cola = sum(np.roll(w ** 2, s) for s in range(0, n, hop))[0]
    return (frames * w / cola).astype(np.float32)


DEC_STATES = []   # (name, shape), filled by build_dec


def build_dec(path):
    g = G("dec", 5)
    z = g.inp("z", F32, [1, Z, "T"])
    states = []

    def state(shape):
        name = f"s{len(states)}"
        g.inp(name, F32, list(shape))
        states.append([name, list(shape), None])
        return name, len(states) - 1

    def causal(x, ch, n):
        """prepend the last n frames of the previous chunk; returns extended x"""
        s, idx = state((1, ch, n))
        ext = g.op("Concat", s, x, axis=2)
        states[idx][2] = g.op("Slice", ext, g.ints(-n), g.ints(2 ** 31 - 1), g.ints(2))
        return ext

    def block(h, d, ff):
        y = g.conv(causal(h, d, 6), d, d, 7, group=d)
        y = g.ln(g.op("Transpose", y, perm=[0, 2, 1]), d)
        y = g.linear(g.silu(g.linear(y, d, ff)), ff, d, gain=0.3)
        return g.op("Add", h, g.op("Transpose", y, perm=[0, 2, 1]))

    def up(h, ci, co):
        ext = causal(h, ci, 1)
        w = g.weight((ci, co, 8), 1 / np.sqrt(ci * 2))
        y = g.op("ConvTranspose", g.silu(ext), w, g.fill((co,), 0.0), strides=[4])
        n4 = g.op("Mul", g.op("Gather", g.op("Shape", h), g.ints(2), axis=0), g.ints(4))
        return g.op("Slice", y, g.ints(4), g.op("Add", n4, g.ints(4)), g.ints(2))

    h = g.conv(causal(z, Z, 6), Z, 384, 7)
    for _ in range(2):                      # 12.5 Hz
        h = block(h, 384, 1152)
    h = up(h, 384, 192)                     # 50 Hz
    for _ in range(2):
        h = block(h, 192, 768)
    h = up(h, 192, 96)                      # 200 Hz
    for _ in range(3):
        h = block(h, 96, 384)
    y = g.linear(g.ln(g.op("Transpose", h, perm=[0, 2, 1]), 96), 96, 4 * 82, gain=0.3)
    y = g.op("Reshape", y, g.ints(-1, 4, 82))                                  # [16T,4,82]
    mag = g.op("Exp", g.op("Min", g.slice(y, 0, 41, 2), g.const(2.0, np.float32)))
    ph = g.slice(y, 41, 82, 2)
    spec = g.op("Concat", g.op("Mul", mag, g.op("Cos", ph)), g.op("Mul", mag, g.op("Sin", ph)), axis=2)
    frames = g.op("MatMul", g.op("Transpose", spec, perm=[1, 0, 2]), g.const(irfft_basis()))   # [4,16T,80]
    frames = g.op("Transpose", frames, perm=[0, 2, 1])
    ola = g.op("ConvTranspose", frames, g.const(np.eye(80, dtype=np.float32).reshape(80, 1, 80)), strides=[20])
    # ola: [4,1,320T+60]; add the previous tail, keep the new one
    tail, ti = state((4, 1, 60))
    pad = g.op("Pad", tail, g.op("Concat", g.ints(0, 0, 0, 0, 0),
                                g.op("Sub", g.op("Gather", g.op("Shape", ola), g.ints(2), axis=0), g.ints(60)),
                                axis=0))
    ola = g.op("Add", ola, pad)
    states[ti][2] = g.op("Slice", ola, g.ints(-60), g.ints(2 ** 31 - 1), g.ints(2))
    bands = g.op("Slice", ola, g.ints(0), g.ints(-60), g.ints(2))              # [4,1,320T]
    bands = g.op("Transpose", bands, perm=[1, 0, 2])                           # [1,4,320T]
    upz = g.op("ConvTranspose", bands, g.const(np.full((4, 1, 1), 4.0, np.float32)), strides=[4], group=4,
               output_padding=[3])                                            # [1,4,1280T]
    ext = causal(upz, 4, 62)
    wav = g.op("Conv", ext, g.const(pqmf_synthesis().reshape(1, 4, 63)))
    g.out(g.op("Reshape", wav, g.ints(-1)), "wav", ["N"])
    for i, (_, shape, new) in enumerate(states):
        g.out(new, f"n{i}", shape)
    DEC_STATES[:] = [(n, s) for n, s, _ in states]
    return g.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--d", type=int, default=448)
    ap.add_argument("--heads", type=int, default=7)
    ap.add_argument("--ffn", type=int, default=1792)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = {"g2p": build_g2p(f"{a.out}/g2p.onnx")}
    p["phone_enc"] = build_phone_enc(f"{a.out}/phone_enc.onnx", a.d)
    p["backbone"] = build_backbone(f"{a.out}/backbone.onnx", a.d, a.heads, a.ffn)
    p["lsd"] = build_lsd(f"{a.out}/lsd.onnx", a.d)
    p["dec"] = build_dec(f"{a.out}/dec.onnx")
    p["primecalm_total"] = p["phone_enc"] + p["backbone"]
    p["total"] = sum(p[k] for k in ("g2p", "phone_enc", "backbone", "lsd", "dec"))
    with open(f"{a.out}/params.json", "w") as f:
        json.dump(p, f, indent=1)
    with open(f"{a.out}/dims.txt", "w") as f:
        f.write(f"{a.d}\n{len(DEC_STATES)}\n" + "".join(f"{s[0]} {s[1]} {s[2]}\n" for _, s in DEC_STATES))
    print(json.dumps(p))


if __name__ == "__main__":
    main()
