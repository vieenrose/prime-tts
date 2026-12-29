# SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0
# Sourced by every Phase 1A job on the AI workstation.
# Datasets & caches are read-only on big-disk-2; checkpoints & logs stay under $RUN_ROOT on /.
export DATA_ROOT=/media/big-disk-2/primetts-v3/codec
export RUN_ROOT=$HOME/primetts-v3-codec-runs
export HF_HOME=/media/big-disk-2/primetts-v3/hf_cache
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token
export TORCH_HOME=/media/big-disk-2/primetts-v3/torch_cache
export XDG_CACHE_HOME=/media/big-disk-2/primetts-v3/xdg_cache
export UV_CACHE_DIR=/media/big-disk-2/primetts-v3/uv_cache
export CUDA_VISIBLE_DEVICES=0          # GPU 1 belongs to the Phase 1B worker
export PYTHONUNBUFFERED=1
PY=$DATA_ROOT/venv/bin/python
