#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
# Phase 2 Step 1: Precompute compact 32-d latent + G2P phone cache + 50 Hz CTC alignments on GPU.
#   systemd-run --user --unit=primetts-v3-p2-cache -p Restart=on-failure -p RestartSec=30 \
#       -p StandardOutput=append:$HOME/primetts-v3-calm-runs/cache.log \
#       -p StandardError=append:$HOME/primetts-v3-calm-runs/cache.log \
#       bash $HOME/primetts-v3-calm-runs/scripts/run_cache_align.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RUN_ROOT/scripts"
note() { echo "$(date -Is) $*" | tee -a "$RUN_ROOT/STATUS.md"; }

note "START cache_data (eval_en, eval_zhtw, eval_aishell3, dev, train)"
$PY cache_data.py \
    --manifest-root "$CODEC_DATA_ROOT/manifest" \
    --eval-aishell3 "$EVAL_AISHELL3" \
    --g2p-model-dir "$G2P_MODEL_DIR" \
    --codec-ckpt "$CODEC_CKPT" \
    --out "$RUN_ROOT/cache" \
    --splits eval_en eval_zhtw eval_aishell3 dev train \
    --batch-size 16 --workers 8

note "START CTC aligner training + forced alignment"
$PY aligner.py \
    --cache "$RUN_ROOT/cache" \
    --out "$RUN_ROOT/aligner" \
    --steps 15000 --batch-size 64 \
    --splits dev eval_en eval_zhtw eval_aishell3 train

note "CACHE_AND_ALIGN_DONE"
