#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
# Phase 2 Step 3: Full PrimeCALM-16k + LSD Flow-Map training with periodic ASR checks -> ONNX export -> full TTS eval.
#   systemd-run --user --unit=primetts-v3-p2-train -p Restart=on-failure -p RestartSec=60 \
#       -p StandardOutput=append:$HOME/primetts-v3-calm-runs/train.log \
#       -p StandardError=append:$HOME/primetts-v3-calm-runs/train.log \
#       bash $HOME/primetts-v3-calm-runs/scripts/run_train.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RUN_ROOT/scripts"
TOTAL_STEPS=${STEPS:-150000}
RUN_DIR="$RUN_ROOT/primary"
mkdir -p "$RUN_DIR"
note() { echo "$(date -Is) $*" | tee -a "$RUN_ROOT/STATUS.md"; }

# Staged milestones for periodic synthesis + ASR checks (resumes cleanly from last.pt)
for MILESTONE in 25000 50000 100000 "$TOTAL_STEPS"; do
    if [ "$MILESTONE" -gt "$TOTAL_STEPS" ]; then
        continue
    fi
    # Check if already past this milestone
    CUR_STEP=0
    if [ -f "$RUN_DIR/last.pt" ]; then
        CUR_STEP=$($PY -c "import torch; print(int(torch.load('$RUN_DIR/last.pt', map_location='cpu', weights_only=True)['step']))" 2>/dev/null || echo 0)
    fi
    if [ "$CUR_STEP" -lt "$MILESTONE" ]; then
        note "TRAIN up to step ${MILESTONE}/${TOTAL_STEPS} (batch 32, GPU 0)"
        $PY train.py \
            --cache "$RUN_ROOT/cache" \
            --run "$RUN_DIR" \
            --codec-onnx "$CODEC_ONNX" \
            --steps "$MILESTONE" --total-steps "$TOTAL_STEPS" \
            --batch-size 32 --lr 5e-4 --warmup 2000 \
            --lsd-start 2000 --lsd-w 1.0 --ptr-w 0.25 --z-noise 0.25 \
            --eval-every 5000 --log-every 500
    fi
    if [ "$MILESTONE" -lt "$TOTAL_STEPS" ] && [ ! -f "$RUN_DIR/eval_step_${MILESTONE}/metrics.json" ]; then
        note "PERIODIC ASR CHECK at step ${MILESTONE} (30 utts/split, 2-step & 1-step LSD)"
        $PY evaluate.py \
            --cache "$RUN_ROOT/cache" \
            --codec-onnx "$CODEC_ONNX" \
            --g2p-model-dir "$G2P_MODEL_DIR" \
            --ckpt "$RUN_DIR/last.pt" \
            --out "$RUN_DIR/eval_step_${MILESTONE}" \
            --configs pt_s2 pt_s1 --limit 30 --threads 8
    fi
done

CKPT="$RUN_DIR/ema_final.pt"
[ -f "$CKPT" ] || CKPT="$RUN_DIR/best.pt"
note "EXPORT ONNX (FP32 + INT8) from $CKPT"
$PY export_onnx.py --ckpt "$CKPT" --out "$RUN_DIR/onnx"

note "EVALUATE end-to-end TTS (eval_en, eval_aishell3, eval_zhtw, eval_v3_60)"
$PY evaluate.py \
    --cache "$RUN_ROOT/cache" \
    --codec-onnx "$CODEC_ONNX" \
    --g2p-model-dir "$G2P_MODEL_DIR" \
    --eval-v3-60 "$RUN_ROOT/scripts/eval_v3_60.jsonl" \
    --onnx-dir "$RUN_DIR/onnx" \
    --out "$RUN_DIR/eval" \
    --configs fp32_s2 fp32_s1 int8_s2 int8_s1 --threads 8

note "PHASE2_TRAIN_AND_EVAL_DONE"
