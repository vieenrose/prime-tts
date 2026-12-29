#!/usr/bin/env python3
"""Post-processing of the generated graphs (run where onnxruntime is installed).

For every model dir: int8 dynamic-quantized backbone and g2p, the precomputed .pvoice KV prefix
(62 latent frames = 5.0 s, obtained by running the real backbone), and parity checks:
  * incremental KV decode == one-shot prefill
  * chunked streaming decoder (1 and 2 frames) == one-shot decode
Also builds frontend.tsv (dictionaries for the C frontend) from the v2.1 resources.
Usage: prepare.py <tts_res dir> <model dir>...
"""
import json
import sys

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

HEAD, Z, LAYERS, PV = 64, 32, 8, 62


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def rope(pos):
    ang = np.asarray(pos, np.float64)[:, None] / (10000.0 ** (np.arange(HEAD // 2) / (HEAD // 2)))[None]
    ang = np.concatenate([ang, ang], 1)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def run_backbone(s, x, z, past, start):
    n, P = x.shape[0], past[0][0].shape[0]
    cos, sin = rope(np.arange(start, start + n))
    mask = np.zeros((n, P + n), np.float32)
    mask[np.arange(P + n)[None, :] > (P + np.arange(n))[:, None]] = -1e9
    feed = {"x": x, "z": z, "cos": cos, "sin": sin, "mask": mask}
    for i, (k, v) in enumerate(past):
        feed[f"pk{i}"], feed[f"pv{i}"] = k, v
    out = s.run(None, feed)
    return out[0], [(out[2 + 2 * i], out[3 + 2 * i]) for i in range(LAYERS)]


def decode(s, states, z, step):
    st = {name: np.zeros(shape, np.float32) for name, shape in states}
    wavs = []
    for i in range(0, z.shape[2], step):
        out = s.run(None, {"z": z[:, :, i:i + step], **st})
        wavs.append(out[0])
        st = {name: out[1 + j] for j, (name, _) in enumerate(states)}
    return np.concatenate(wavs)


def check(d):
    rng = np.random.default_rng(0)
    bb = session(f"{d}/backbone.onnx")
    dim = bb.get_inputs()[0].shape[1]
    x = rng.standard_normal((PV, dim)).astype(np.float32) * 0.3
    z = rng.standard_normal((PV, Z)).astype(np.float32)
    empty = [(np.zeros((0, HEAD), np.float32),) * 2 for _ in range(LAYERS)]
    h_full, kv = run_backbone(bb, x, z, empty, 0)
    with open(f"{d}/voice.pvoice", "wb") as f:
        for k, v in kv:
            f.write(k.tobytes())
            f.write(v.tobytes())
    h_a, past = run_backbone(bb, x[:40], z[:40], empty, 0)
    steps = []
    for i in range(40, PV):
        h, past = run_backbone(bb, x[i:i + 1], z[i:i + 1], past, i)
        steps.append(h)
    err_kv = float(np.abs(np.concatenate([h_a] + steps) - h_full).max())

    dec = session(f"{d}/dec.onnx")
    states = [(i.name, i.shape) for i in dec.get_inputs()[1:]]
    lat = rng.standard_normal((1, Z, 12)).astype(np.float32)
    full = decode(dec, states, lat, 12)
    errs = {step: float(np.abs(decode(dec, states, lat, step) - full).max()) for step in (1, 2)}
    assert full.shape[0] == 12 * 1280 and np.isfinite(full).all()
    print(f"{d}: kv_step_vs_prefill_maxerr={err_kv:.2e} dec_stream_maxerr={errs} "
          f"wav_rms={float(np.sqrt((full ** 2).mean())):.3f}")
    assert err_kv < 1e-3 and max(errs.values()) < 1e-3 * max(1.0, float(np.abs(full).max()))


def quantize(d):
    quantize_dynamic(f"{d}/backbone.onnx", f"{d}/backbone.int8.onnx", op_types_to_quantize=["MatMul"],
                     weight_type=QuantType.QInt8, extra_options={"MatMulConstBOnly": True})
    quantize_dynamic(f"{d}/g2p.onnx", f"{d}/g2p.int8.onnx", op_types_to_quantize=["MatMul", "Conv"],
                     weight_type=QuantType.QUInt8, extra_options={"MatMulConstBOnly": True})


def frontend_tsv(res, path):
    g = json.load(open(f"{res}/g2pw.json", encoding="utf-8"))
    symbols = json.load(open(f"{res}/symbol_table.json", encoding="utf-8"))["symbols"]
    label_id = {l: i for i, l in enumerate(g["labels"])}
    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(symbols):
            f.write(f"S\t{i}\t{s}\n")
        for i, l in enumerate(g["labels"]):
            f.write(f"L\t{i}\t{l}\n")
        for i, ch in enumerate(g["chars"]):
            allowed = g["char2ph"].get(ch)
            if len(ch) == 1 and allowed:
                ids = [a if isinstance(a, int) else label_id[a] for a in allowed]
                f.write(f"P\t{ord(ch)}\t{i}\t{','.join(map(str, ids))}\n")
        for ch, reading in g["single"].items():
            if len(ch) == 1:
                f.write(f"C\t{ord(ch)}\t{reading}\n")
        words = {}
        for line in open(f"{res}/cmudict.txt", encoding="utf-8"):
            parts = line.split()
            if len(parts) > 1:
                words[parts[0]] = " ".join(parts[1:])
        for w in sorted(words, key=lambda s: s.encode()):
            f.write(f"E\t{w}\t{words[w]}\n")
    print(f"{path}: {len(symbols)} symbols, {len(g['chars'])} polyphone chars, {len(words)} English words")


if __name__ == "__main__":
    res, dirs = sys.argv[1], sys.argv[2:]
    for d in dirs:
        check(d)
        quantize(d)
    frontend_tsv(res, f"{dirs[0]}/../frontend.tsv")
