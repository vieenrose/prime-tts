# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
# Sourced by Phase 2 training/evaluation scripts. Override paths via environment variables.
export DATA_ROOT=${DATA_ROOT:-./data}
export CODEC_DATA_ROOT=${CODEC_DATA_ROOT:-$DATA_ROOT/codec}
export G2P_MODEL_DIR=${G2P_MODEL_DIR:-$DATA_ROOT/g2p/models_v2}
export CODEC_RUN_ROOT=${CODEC_RUN_ROOT:-./runs/codec}
export CODEC_CKPT=${CODEC_CKPT:-$CODEC_RUN_ROOT/zhtw_v2/ema_final.pt}
export CODEC_ONNX=${CODEC_ONNX:-$CODEC_RUN_ROOT/zhtw_v2/primedec_16k.onnx}
export EVAL_AISHELL3=${EVAL_AISHELL3:-$CODEC_RUN_ROOT/manifests/eval_aishell3.jsonl}
export RUN_ROOT=${RUN_ROOT:-./runs/calm}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
