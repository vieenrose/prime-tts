#!/usr/bin/env bash
# Full benchmark matrix, same script on both hosts. Run from the benchmark root:
#   PY=<python with numpy+onnxruntime> THREADS="1:5 4:5-8" [GUARD=src/guard.sh] src/run_bench.sh out.jsonl
# THREADS entries are <thread count>:<taskset cpu list>.
set -eu
OUT=$1
PY=${PY:?} THREADS=${THREADS:?} GUARD=${GUARD:-}
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
: > "$OUT"
U=src/utterances.tsv
v3() { # <cpus> <model> <threads> <tag> [options...]
    local cpus=$1 model=$2 t=$3 tag=$4; shift 4
    $GUARD taskset -c "$cpus" ./runner --models "models/$model" --dict models/frontend.tsv --utts $U \
        --threads "$t" --tag "$tag" "$@" >> "$OUT"
}
V21=(--model v21/primetts_v21_3voice.onnx --g2pw v21/g2pw_int8.onnx --res res --utts $U --ids v21/ids.json)
for e in $THREADS; do
    t=${e%%:*} c=${e#*:}
    echo "== $t thread(s) on cpu $c: v2.1" >&2
    $GUARD taskset -c "$c" "$PY" src/bench_v21.py full "${V21[@]}" --threads "$t" >> "$OUT" || echo "!! v2.1 full t=$t failed (rc=$?)" >&2
    $GUARD taskset -c "$c" "$PY" src/bench_v21.py acoustic "${V21[@]}" --threads "$t" >> "$OUT" || echo "!! v2.1 acoustic t=$t failed (rc=$?)" >&2
    for steps in 1 2; do for emit in 1 2; do
        echo "== v3 primary fp32 t=$t steps=$steps emit=$emit" >&2
        v3 "$c" primary "$t" primary --steps $steps --emit $emit
    done; done
    for steps in 1 2; do
        echo "== v3 primary int8 t=$t steps=$steps" >&2
        v3 "$c" primary "$t" primary --int8 --steps $steps
    done
    echo "== v3 slim, no-chunking t=$t" >&2
    v3 "$c" slim "$t" slim
    v3 "$c" slim "$t" slim --int8
    v3 "$c" primary "$t" primary --nochunk
done
