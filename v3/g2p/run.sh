#!/usr/bin/env bash
# AIW pipeline after data generation (GPU 1 only): train OOV G2P, train polyphone model, export ONNX.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=1
B=/media/big-disk-2/primetts-v3/g2p
PY=$HOME/.venvs/vllm/bin/python
status() { echo "- $(date -Is) $*" >> "$B/STATUS.md"; }
cd "$B/src"
status "waiting for data generation"
while systemctl --user is-active --quiet primetts-v3-p1b-g2p-gen; do sleep 30; done
test -s "$B/data/poly_train.jsonl"
status "data: $(wc -l < "$B/data/poly_train.jsonl") sentences; training OOV G2P"
$PY train_oov.py "$B/models" > "$B/logs/train_oov.log" 2>&1
status "OOV: $(tail -1 "$B/logs/train_oov.log"); training polyphone model"
$PY train_poly.py "$B/data/poly_train.jsonl" "$B/models" > "$B/logs/train_poly.log" 2>&1
status "done: $(tail -1 "$B/logs/train_poly.log")"
