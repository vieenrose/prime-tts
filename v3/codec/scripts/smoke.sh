#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
# End-to-end smoke test on open kyutai/mimi (on-the-fly) + LinearVAEBottleneck + PrimeDec-16k.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RUN_ROOT/scripts"
RUN_DIR="$RUN_ROOT/smoke"
rm -rf "$RUN_DIR"
$PY train.py --manifest-root "$DATA_ROOT/manifest" --run "$RUN_DIR" --steps 2000 --adv-start 1000 --kl-warmup 500
$PY export_onnx.py "$RUN_DIR/smoke.onnx" --ckpt "$RUN_DIR/ema_final.pt"
$PY evaluate.py --manifest-root "$DATA_ROOT/manifest" --out "$RUN_DIR/eval" --ckpt "$RUN_DIR/ema_final.pt" --limit 8
echo SMOKE_OK
