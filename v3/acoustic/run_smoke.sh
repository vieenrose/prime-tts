#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
# Phase 2 Step 2: End-to-end smoke test (train 400 steps -> export ONNX + parity <1e-5 -> WAV synthesis via primedec_16k.onnx).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RUN_ROOT/scripts"
SMOKE_DIR="$RUN_ROOT/smoke"
rm -rf "$SMOKE_DIR"
mkdir -p "$SMOKE_DIR"

echo "=== 1. Smoke train (400 steps) ==="
$PY train.py \
    --cache "$RUN_ROOT/cache" \
    --run "$SMOKE_DIR" \
    --codec-onnx "$CODEC_ONNX" \
    --steps 400 --batch-size 16 --warmup 50 --lsd-start 100 \
    --eval-every 200 --log-every 100 --smoke

echo "=== 2. Export ONNX (FP32 + INT8) and verify parity < 1e-5 ==="
$PY export_onnx.py --ckpt "$SMOKE_DIR/ema_final.pt" --out "$SMOKE_DIR/onnx"

echo "=== 3. End-to-end ONNX streaming synthesis + WAV via primedec_16k.onnx ==="
$PY -c "
import json, numpy as np, soundfile as sf
from pathlib import Path
from infer import OnnxTTS
cache = Path('$RUN_ROOT/cache')
rows = [json.loads(x) for x in open(cache / 'eval_en.jsonl')]
z = np.memmap(cache / 'eval_en.z.bin', dtype=np.float16, mode='r').reshape(-1, 32)
ph = np.memmap(cache / 'eval_en.ph.bin', dtype=np.uint8, mode='r').reshape(-1, 3)
r0 = rows[0]
p0 = np.array(ph[r0['ph_off']:r0['ph_off'] + r0['n_phones']], dtype=np.int64)
pz = np.array(z[r0['z_off']:r0['z_off'] + min(r0['frames'], 62)], dtype=np.float32)
for int8 in (False, True):
    tts = OnnxTTS(Path('$SMOKE_DIR/onnx'), Path('$CODEC_ONNX'), int8=int8, threads=4)
    for steps in (1, 2):
        res = tts.synthesize(p0[:, 0], p0[:, 1], p0[:, 2], prompt_z=pz, steps=steps, max_frames=60)
        tag = f\"{'int8' if int8 else 'fp32'}_s{steps}\"
        sf.write(Path('$SMOKE_DIR') / f'smoke_{tag}.wav', np.clip(res['wav'], -1, 1), 16000)
        print(f'smoke {tag}: frames={len(res[\"z\"])} samples={len(res[\"wav\"])} eos={res[\"eos\"]} peak={np.abs(res[\"wav\"]).max():.3f}')
"
echo "=== SMOKE TEST PASSED ==="
