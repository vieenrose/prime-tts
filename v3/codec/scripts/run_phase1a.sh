#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
# On-the-fly kyutai/mimi training -> ONNX export -> copy-synthesis evaluation.
# Writes only to $RUN_ROOT (~/primetts-v3-codec-runs on /); reads datasets/manifests read-only from big-disk-2.
#   systemd-run --user --unit=primetts-v3-p1a-codec -p Restart=on-failure -p RestartSec=60 \
#       -p StandardOutput=append:$RUN_ROOT/run.log -p StandardError=append:$RUN_ROOT/run.log \
#       bash $RUN_ROOT/scripts/run_phase1a.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RUN_ROOT/scripts"
STEPS=${STEPS:-300000}
RUN_DIR="$RUN_ROOT/base"
mkdir -p "$RUN_DIR"
note() { echo "$(date -Is) $*" | tee -a "$RUN_ROOT/STATUS.md"; }

note "train ${STEPS} steps on-the-fly (live: $RUN_DIR/STATUS.md, train.log)"
$PY train.py --manifest-root "$DATA_ROOT/manifest" --run "$RUN_DIR" --steps "$STEPS"
CKPT="$RUN_DIR/ema_final.pt"
[ -f "$CKPT" ] || CKPT="$RUN_DIR/best.pt"
note "export ONNX from $CKPT"
$PY export_onnx.py "$RUN_DIR/primedec_16k.onnx" --ckpt "$CKPT"
note "evaluate $CKPT"
$PY evaluate.py --manifest-root "$DATA_ROOT/manifest" --out "$RUN_DIR/eval" --ckpt "$CKPT"
note "PHASE1A_DONE"
