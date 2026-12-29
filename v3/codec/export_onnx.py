# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Export PrimeDec-16k to a stateful ONNX graph (same I/O contract as the Phase 0 dec.onnx:
z, s0..sN -> wav, n0..nN) and check streaming-vs-batch parity in onnxruntime (< 1e-5).
Usage: python export_onnx.py out.onnx [--ckpt ema.pt] [--variant base]
"""
import argparse

import numpy as np
import onnxruntime as ort
import torch

from primedec import Z, build


class Stateful(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, z, *states):
        wav, new = self.m(z, list(states))
        return (wav.reshape(-1), *new)


def decode(sess, shapes, z, step):
    st = {f"s{i}": np.zeros(s, np.float32) for i, s in enumerate(shapes)}
    out = []
    for i in range(0, z.shape[2], step):
        r = sess.run(None, {"z": z[:, :, i:i + step], **st})
        out.append(r[0])
        st = {f"s{j}": r[1 + j] for j in range(len(shapes))}
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--ckpt")
    ap.add_argument("--variant", default="base")
    a = ap.parse_args()
    torch.manual_seed(0)
    m = build(a.variant)
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
        m = build(ck["variant"])
        m.load_state_dict(ck["ema"])
    else:                                   # random weights: make the output loud enough for the parity test
        with torch.no_grad():
            m.head.weight.mul_(10)
            m.head.bias.zero_()
    m.eval()
    shapes = m.state_shapes()
    n = len(shapes)
    torch.onnx.export(
        Stateful(m), (torch.zeros(1, Z, 3), *[torch.zeros(s) for s in shapes]), a.out, opset_version=17,
        input_names=["z"] + [f"s{i}" for i in range(n)], output_names=["wav"] + [f"n{i}" for i in range(n)],
        dynamic_axes={"z": {2: "T"}, "wav": {0: "N"}}, dynamo=False)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(a.out, so, providers=["CPUExecutionProvider"])
    z = np.random.default_rng(0).standard_normal((1, Z, 63)).astype(np.float32)
    full = decode(sess, shapes, z, 63)
    with torch.no_grad():
        ref = m(torch.from_numpy(z))[0].numpy()
    errs = {s: float(np.abs(decode(sess, shapes, z, s) - full).max()) for s in (1, 2, 5)}
    print(f"params={sum(p.numel() for p in m.parameters())} states={n} peak={np.abs(full).max():.4f} "
          f"stream_vs_batch={errs} onnx_vs_torch={np.abs(full - ref).max():.2e}")
    assert full.shape == (63 * 1280,) and max(errs.values()) < 1e-5


if __name__ == "__main__":
    main()
