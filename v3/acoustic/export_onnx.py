# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
"""Export PrimeCALM-16k (phone_enc.onnx, backbone.onnx, lsd.onnx) matching Phase 0 I/O contract.

Also produces INT8 dynamic-quantized backbone.int8.onnx and verifies PyTorch-vs-ONNX parity < 1e-5.
Usage:
  python export_onnx.py --ckpt runs/primary/ema_final.pt --out runs/primary/onnx
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from model import D_MODEL, HEAD_DIM, N_LAYERS, Z_DIM, PrimeCALM, rope_cos_sin


class BackboneStepWrapper(torch.nn.Module):
    def __init__(self, bb):
        super().__init__()
        self.bb = bb

    def forward(self, x, z, cos, sin, mask, *past_kv):
        return self.bb.forward_step(x, z, cos, sin, mask, *past_kv)


def export_all(model: PrimeCALM, out_dir: Path, quantize_int8: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()

    # 1. phone_enc.onnx
    pe_path = out_dir / "phone_enc.onnx"
    torch.onnx.export(
        model.phone_enc,
        (torch.zeros(5, dtype=torch.int64), torch.zeros(5, dtype=torch.int64), torch.zeros(5, dtype=torch.int64)),
        str(pe_path),
        opset_version=17,
        input_names=["ids", "tone", "lang"],
        output_names=["u"],
        dynamic_axes={"ids": {0: "n"}, "tone": {0: "n"}, "lang": {0: "n"}, "u": {0: "n"}},
        dynamo=False,
    )
    onnx.checker.check_model(str(pe_path))

    # 2. backbone.onnx
    bb_path = out_dir / "backbone.onnx"
    in_names = ["x", "z", "cos", "sin", "mask"]
    out_names = ["h", "ptr"]
    dyn = {
        "x": {0: "n"}, "z": {0: "n"}, "cos": {0: "n"}, "sin": {0: "n"},
        "mask": {0: "n", 1: "S"}, "h": {0: "n"}, "ptr": {0: "n"},
    }
    past = []
    for i in range(N_LAYERS):
        in_names.extend([f"pk{i}", f"pv{i}"])
        out_names.extend([f"nk{i}", f"nv{i}"])
        dyn[f"pk{i}"] = {0: "P"}
        dyn[f"pv{i}"] = {0: "P"}
        dyn[f"nk{i}"] = {0: "S"}
        dyn[f"nv{i}"] = {0: "S"}
        past.extend([torch.zeros(3, HEAD_DIM), torch.zeros(3, HEAD_DIM)])

    torch.onnx.export(
        BackboneStepWrapper(model.backbone),
        (torch.zeros(2, D_MODEL), torch.zeros(2, Z_DIM), torch.zeros(2, HEAD_DIM),
         torch.zeros(2, HEAD_DIM), torch.zeros(2, 5), *past),
        str(bb_path),
        opset_version=17,
        input_names=in_names,
        output_names=out_names,
        dynamic_axes=dyn,
        dynamo=False,
    )
    onnx.checker.check_model(str(bb_path))

    # 3. lsd.onnx
    lsd_path = out_dir / "lsd.onnx"
    torch.onnx.export(
        model.lsd,
        (torch.zeros(1, D_MODEL), torch.zeros(1, Z_DIM), torch.zeros(1, 2)),
        str(lsd_path),
        opset_version=17,
        input_names=["h", "z", "st"],
        output_names=["v"],
        dynamo=False,
    )
    onnx.checker.check_model(str(lsd_path))

    # Verify PyTorch-vs-ONNX parity (< 1e-5)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    s_pe = ort.InferenceSession(str(pe_path), so, providers=["CPUExecutionProvider"])
    s_bb = ort.InferenceSession(str(bb_path), so, providers=["CPUExecutionProvider"])
    s_lsd = ort.InferenceSession(str(lsd_path), so, providers=["CPUExecutionProvider"])

    torch.manual_seed(123)
    ids = torch.randint(0, 88, (11,), dtype=torch.int64)
    tone = torch.randint(0, 6, (11,), dtype=torch.int64)
    lang = torch.randint(0, 2, (11,), dtype=torch.int64)
    with torch.no_grad():
        u_pt = model.phone_enc(ids, tone, lang)
    u_ox = s_pe.run(None, {"ids": ids.numpy(), "tone": tone.numpy(), "lang": lang.numpy()})[0]
    err_pe = float(np.abs(u_pt.numpy() - u_ox).max())
    rel_pe = err_pe / max(float(np.abs(u_pt.numpy()).max()), 1.0)

    # Backbone prefill + 3 streaming steps (PyTorch vs ONNX, AND ONNX streaming vs ONNX single-batch)
    pv = torch.randn(8, Z_DIM)
    z_aud = torch.randn(3, Z_DIM)
    kv_pt = [torch.zeros(0, HEAD_DIM) for _ in range(2 * N_LAYERS)]
    kv_ox = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": np.zeros((0, HEAD_DIM), np.float32) for j in range(2 * N_LAYERS)}
    pos = 0
    err_h, err_ptr = 0.0, 0.0
    hs_ox, ptrs_ox = [], []
    segs = [(torch.zeros(8, D_MODEL), pv), (u_pt, torch.zeros(11, Z_DIM))] + [
        (u_pt[i:i + 1], z_aud[i:i + 1]) for i in range(3)
    ]
    for seg_x, seg_z in segs:
        n = seg_x.shape[0]
        P = kv_pt[0].shape[0]
        cos, sin = rope_cos_sin(torch.arange(pos, pos + n))
        mask = torch.zeros(n, P + n)
        for i in range(n):
            mask[i, P + i + 1:] = -1e9
        with torch.no_grad():
            out_pt = model.backbone.forward_step(seg_x, seg_z, cos, sin, mask, *kv_pt)
        feed = {"x": seg_x.numpy(), "z": seg_z.numpy(), "cos": cos.numpy(), "sin": sin.numpy(), "mask": mask.numpy(), **kv_ox}
        out_ox = s_bb.run(None, feed)
        err_h = max(err_h, float(np.abs(out_pt[0].numpy() - out_ox[0]).max()))
        err_ptr = max(err_ptr, float(np.abs(out_pt[1].numpy() - out_ox[1]).max()))
        hs_ox.append(out_ox[0])
        ptrs_ox.append(out_ox[1])
        kv_pt = list(out_pt[2:])
        kv_ox = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": out_ox[2 + j] for j in range(2 * N_LAYERS)}
        pos += n

    # ONNX streaming vs ONNX single-batch parity
    x_all = torch.cat([s[0] for s in segs], dim=0).numpy()
    z_all = torch.cat([s[1] for s in segs], dim=0).numpy()
    N_all = len(x_all)
    cos_all, sin_all = rope_cos_sin(torch.arange(N_all))
    mask_all = np.zeros((N_all, N_all), dtype=np.float32)
    for i in range(N_all):
        mask_all[i, i + 1:] = -1e9
    empty_kv = {f"p{'k' if j % 2 == 0 else 'v'}{j // 2}": np.zeros((0, HEAD_DIM), np.float32) for j in range(2 * N_LAYERS)}
    out_batch = s_bb.run(None, {"x": x_all, "z": z_all, "cos": cos_all.numpy(), "sin": sin_all.numpy(), "mask": mask_all, **empty_kv})
    stream_err_h = float(np.abs(np.concatenate(hs_ox, axis=0) - out_batch[0]).max())
    stream_err_ptr = float(np.abs(np.concatenate(ptrs_ox, axis=0) - out_batch[1]).max())

    # LSD head parity
    h_in = torch.randn(1, D_MODEL)
    z_in = torch.randn(1, Z_DIM)
    st_in = torch.tensor([[0.0, 0.5]], dtype=torch.float32)
    with torch.no_grad():
        v_pt = model.lsd(h_in, z_in, st_in)
    v_ox = s_lsd.run(None, {"h": h_in.numpy(), "z": z_in.numpy(), "st": st_in.numpy()})[0]
    err_lsd = float(np.abs(v_pt.numpy() - v_ox).max())

    stats = {
        "params": model.param_counts(),
        "parity_max_abs_err": {
            "phone_enc": err_pe,
            "phone_enc_rel": rel_pe,
            "backbone_h": err_h,
            "backbone_ptr": err_ptr,
            "backbone_stream_vs_batch_h": stream_err_h,
            "backbone_stream_vs_batch_ptr": stream_err_ptr,
            "lsd": err_lsd,
        },
        "sizes_mb": {
            "phone_enc": round(pe_path.stat().st_size / 1e6, 2),
            "backbone": round(bb_path.stat().st_size / 1e6, 2),
            "lsd": round(lsd_path.stat().st_size / 1e6, 2),
        },
    }

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        bb_i8 = out_dir / "backbone.int8.onnx"
        quantize_dynamic(str(bb_path), str(bb_i8), weight_type=QuantType.QUInt8)
        stats["sizes_mb"]["backbone_int8"] = round(bb_i8.stat().st_size / 1e6, 2)

    (out_dir / "export_stats.json").write_text(json.dumps(stats, indent=1) + "\n", "utf-8")
    print(json.dumps(stats, indent=1), flush=True)
    assert max(rel_pe, err_h, err_ptr, stream_err_h, stream_err_ptr, err_lsd) < 1e-5, f"Parity failed: {stats['parity_max_abs_err']}"
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-int8", action="store_true")
    a = ap.parse_args()
    m = PrimeCALM()
    if a.ckpt:
        ck = torch.load(a.ckpt.expanduser(), map_location="cpu", weights_only=True)
        sd = ck.get("ema", ck.get("model", ck))
        m.load_state_dict(sd)
    export_all(m, a.out.expanduser(), quantize_int8=not a.no_int8)


if __name__ == "__main__":
    main()
