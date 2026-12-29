#!/usr/bin/env python3
"""ORT integer kernels vs exact numpy, on every core.

ORT picks its MLAS kernels at run time, so a CPU that advertises i8mm gets i8mm kernels
whatever our own compiler flags say. Run this before trusting int8 timings on a new core."""
import os

import numpy as np
import onnxruntime as ort
from onnx import TensorProto as T, helper


def session(k, b):
    g = helper.make_graph(
        [helper.make_node("MatMulInteger", ["a", "b", "az", "bz"], ["y"])], "g",
        [helper.make_tensor_value_info("a", T.UINT8, [None, k])],
        [helper.make_tensor_value_info("y", T.INT32, None)],
        [helper.make_tensor("b", T.INT8, b.shape, b.tobytes(), raw=True),
         helper.make_tensor("az", T.UINT8, [], [128]), helper.make_tensor("bz", T.INT8, [], [0])])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    return ort.InferenceSession(m.SerializeToString(), o, providers=["CPUExecutionProvider"])


rng = np.random.default_rng(0)
bad = total = 0
for cpu in sorted(os.sched_getaffinity(0)):
    os.sched_setaffinity(0, {cpu})
    for rows, k, n in [(1, 448, 1792), (1, 896, 448), (62, 448, 448), (7, 193, 1305), (125, 192, 192)]:
        b = rng.integers(-128, 128, (k, n), dtype=np.int8)
        s = session(k, b)
        for _ in range(5):
            a = rng.integers(0, 256, (rows, k), dtype=np.uint8)
            bad += not np.array_equal(s.run(None, {"a": a})[0], (a.astype(np.int64) - 128) @ b.astype(np.int64))
            total += 1
print(f"MatMulInteger: {bad} mismatches / {total}")
