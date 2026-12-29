#!/usr/bin/env bash
# Run a command without endangering a busy host: refuses to start below MIN_START_MB of
# MemAvailable, makes our processes the first OOM victims, and kills OUR process group only
# if MemAvailable drops below MIN_RUN_MB (oom-guard's floor on the DGX Spark is 4 GiB).
MIN_START_MB=${MIN_START_MB:-4600}
MIN_RUN_MB=${MIN_RUN_MB:-4350}
avail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
a=$(avail)
if [ "$a" -lt "$MIN_START_MB" ]; then echo "guard: only ${a} MB available, not starting" >&2; exit 75; fi
setsid bash -c 'echo 1000 > /proc/self/oom_score_adj; exec "$@"' _ "$@" &
pid=$!
low=$a
while kill -0 "$pid" 2>/dev/null; do
    a=$(avail); [ "$a" -lt "$low" ] && low=$a
    if [ "$a" -lt "$MIN_RUN_MB" ]; then
        echo "guard: ${a} MB available, stopping our job" >&2
        kill -TERM -- "-$pid"; sleep 2; kill -KILL -- "-$pid" 2>/dev/null
        exit 75
    fi
    sleep 0.2
done
wait "$pid"; rc=$?
echo "guard: lowest MemAvailable during job ${low} MB" >&2
exit $rc
