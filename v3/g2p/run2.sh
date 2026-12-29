#!/usr/bin/env bash
# AIW, GPU 1 only: retrain the polyphone model on the relabelled data (poly_train_v2.jsonl), then evaluate.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
B=/media/big-disk-2/primetts-v3/g2p
PY=$HOME/.venvs/vllm/bin/python
status() { echo "- $(date -Is) $*" >> "$B/STATUS.md"; }
cd "$B/src"
mkdir -p "$B/models_v2"
cp "$B"/models/oov* "$B/models_v2/"
status "v2: training polyphone model on poly_train_v2.jsonl"
$PY train_poly.py "$B/data/poly_train_v2.jsonl" "$B/models_v2" > "$B/logs/train_poly_v2.log" 2>&1
status "v2: trained: $(tail -1 "$B/logs/train_poly_v2.log")"
