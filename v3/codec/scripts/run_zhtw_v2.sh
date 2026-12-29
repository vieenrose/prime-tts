#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
# Follow-up zhtw_v2 run: warm-start from base/last.pt with upsampled Mandarin/zh-TW
# (libritts_r=0.40, aishell3=0.30, cv_zhtw=0.30), reduced KL=0.01, excluding eval_aishell3 speakers.
#   systemd-run --user --unit=primetts-v3-p1a-zhtw-v2 -p Restart=on-failure -p RestartSec=60 \
#       -p StandardOutput=append:$RUN_ROOT/zhtw_v2.log -p StandardError=append:$RUN_ROOT/zhtw_v2.log \
#       bash $RUN_ROOT/scripts/run_zhtw_v2.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RUN_ROOT/scripts"
STEPS=${STEPS:-150000}
RUN_DIR="$RUN_ROOT/zhtw_v2"
mkdir -p "$RUN_DIR"
note() { echo "$(date -Is) $*" | tee -a "$RUN_ROOT/STATUS.md"; }

note "zhtw_v2: train ${STEPS} steps (warm-start base, 40/30/30 EN/AISHELL3/CV-zhTW, KL=0.01)"
$PY train.py \
    --manifest-root "$DATA_ROOT/manifest" \
    --run "$RUN_DIR" \
    --init-from "$RUN_ROOT/base/last.pt" \
    --exclude-speakers-from "$RUN_ROOT/manifests/eval_aishell3.jsonl" \
    --corpus-weights "libritts_r=0.4,aishell3=0.3,cv_zhtw=0.3" \
    --kl-weight 0.01 \
    --kl-warmup 0 \
    --adv-start 0 \
    --lr 2.5e-4 \
    --lr-d 1e-4 \
    --steps "$STEPS"
CKPT="$RUN_DIR/ema_final.pt"
[ -f "$CKPT" ] || CKPT="$RUN_DIR/best.pt"
note "zhtw_v2: export ONNX from $CKPT"
$PY export_onnx.py "$RUN_DIR/primedec_16k.onnx" --ckpt "$CKPT"
note "zhtw_v2: evaluate $CKPT on eval_zhtw eval_aishell3 eval_en"
$PY evaluate.py \
    --manifest-root "$DATA_ROOT/manifest" \
    --extra-manifest-root "$RUN_ROOT/manifests" \
    --splits eval_zhtw eval_aishell3 eval_en \
    --out "$RUN_DIR/eval" \
    --ckpt "$CKPT"
note "ZHTW_V2_DONE"
