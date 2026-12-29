#!/usr/bin/env bash
# 4 concurrent 1-thread v3 streams, one per core (Jetson Nano). Run from the benchmark root,
# only when nothing else is being measured:  src/concurrency.sh conc.jsonl
# The four processes run the same utterances in the same order, so they overlap for the
# whole run (up to a small drift at utterance boundaries). Summarised by summarize.py.
set -eu
OUT=$1
export LC_ALL=C
: > "$OUT"
for cfg in "primary:" "primary:--int8" "slim:--int8"; do
    model=${cfg%%:*} opt=${cfg#*:}
    tag=conc4-$model${opt:+-int8}
    echo "== $tag" >&2
    pids=
    for cpu in 0 1 2 3; do
        taskset -c $cpu ./runner --models "models/$model" --dict models/frontend.tsv --utts src/utterances.tsv \
            --threads 1 --tag "$tag" $opt > "$OUT.$cpu" &
        pids="$pids $!"
    done
    for p in $pids; do wait "$p"; done
    cat "$OUT".[0-3] >> "$OUT"
    rm "$OUT".[0-3]
done
