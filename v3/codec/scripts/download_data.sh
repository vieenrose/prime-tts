#!/usr/bin/env bash
# Resumable download of the Phase 1A audio (LibriTTS-R, AISHELL-3, Common Voice zh-TW) on AI Workstation.
#   systemd-run --user --unit=primetts-v3-p1a-codec-data bash .../download_data.sh
# openslr.org answered 503 (2026-12-28), so all three corpora come from Hugging Face copies.
set -euo pipefail

ROOT=${ROOT:-/media/big-disk-2/primetts-v3/codec}
MIN_FREE_GB=50
export HF_HOME=/media/big-disk-2/primetts-v3/hf_cache
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token
HF=$HOME/.local/bin/hf

mkdir -p "$ROOT/data" "$HF_HOME"
status() { echo "$(date -Is) $*" | tee -a "$ROOT/STATUS.md"; }

fetch() { # <dir> <dataset repo> <GB to be written> [include patterns...]
    local dst="$ROOT/data/$1" repo=$2 gb=$3 free; shift 3
    [[ -e "$dst/.done" ]] && return 0
    free=$(df --output=avail -BG "$ROOT" | tail -1 | tr -dc 0-9)
    if (( free - gb < MIN_FREE_GB )); then status "STOP: ${free} GB free, cannot write $gb GB"; exit 1; fi
    status "download $repo -> $dst"
    local try
    for try in $(seq 1 20); do
        if "$HF" download "$repo" --repo-type dataset --local-dir "$dst" ${1:+--include "$@"} >/dev/null; then
            touch "$dst/.done"; status "done $repo ($(du -sh "$dst" | cut -f1))"; return 0
        fi
        status "retry $try $repo"; sleep 60
    done
    status "FAILED $repo"; return 1
}

fetch cv_zhtw fsicoli/common_voice_22_0 3 'transcript/zh-TW/*' 'audio/zh-TW/train/*' 'audio/zh-TW/dev/*' \
    'audio/zh-TW/test/*' 'audio/zh-TW/other/*'
fetch libritts_r mythicinfinity/libritts_r 45 'README.md' 'data/test.clean/*' 'data/dev.clean/*' \
    'data/train.clean.100/*' 'data/train.clean.360/*'
fetch aishell3 SMIIP-lab/AISHELL-3 40

A="$ROOT/data/aishell3"
if [[ ! -e "$A/.extracted" ]]; then
    status "extract aishell3"
    mkdir -p "$A/x"
    tar -xzf "$A/data_aishell3.tgz" -C "$A/x"
    touch "$A/.extracted"
    rm "$A/data_aishell3.tgz"
    status "done extract aishell3"
fi
status "all downloads finished"
