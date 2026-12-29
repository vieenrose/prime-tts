# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Streaming decoder time per 80 ms frame (numpy + onnxruntime only, runs on the edge boards).
Usage: taskset -c 2,3 python bench_dec.py --threads 2 a.onnx [b.onnx ...]
"""
import argparse
import time

import numpy as np
import onnxruntime as ort


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--frames", type=int, default=125)
    a = ap.parse_args()
    for path in a.models:
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        zeros = {i.name: np.zeros(i.shape, np.float32) for i in sess.get_inputs()[1:]}
        z = np.random.default_rng(0).standard_normal((1, 32, a.frames)).astype(np.float32)
        runs = []
        for rep in range(8):
            st, t0 = dict(zeros), time.perf_counter()
            for i in range(a.frames):
                out = sess.run(None, {"z": z[:, :, i:i + 1], **st})
                st = {f"s{j}": out[1 + j] for j in range(len(zeros))}
            runs.append((time.perf_counter() - t0) * 1000 / a.frames)
        print(f"{path} threads={a.threads} ms/frame median={np.median(runs[3:]):.2f} "
              f"min={min(runs[3:]):.2f} max={max(runs[3:]):.2f}", flush=True)


if __name__ == "__main__":
    main()
