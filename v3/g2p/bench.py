#!/usr/bin/env python3
"""End-to-end frontend latency (raw text -> ids) on the Phase 0 utterances.

    bench.py --models DIR --utterances utterances.tsv --threads 2 [--runs 30]
"""
import argparse
import json
import pathlib
import statistics
import time

from frontend import Frontend

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True)
ap.add_argument("--utterances", required=True)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--runs", type=int, default=30)
a = ap.parse_args()
rows = [x.split("\t") for x in pathlib.Path(a.utterances).read_text("utf-8").strip().split("\n")]
for int8 in (False, True):
    t0 = time.perf_counter()
    fe = Frontend(a.models, int8=int8, threads=a.threads)
    load = (time.perf_counter() - t0) * 1000
    for name, _, text in rows:
        fe(text)
        ms = []
        for _ in range(a.runs):
            t0 = time.perf_counter()
            out = fe(text)
            ms.append((time.perf_counter() - t0) * 1000)
        print(json.dumps({"precision": "int8" if int8 else "fp32", "utterance": name, "threads": a.threads,
                          "median_ms": round(statistics.median(ms), 2),
                          "p90_ms": round(sorted(ms)[int(0.9 * len(ms))], 2),
                          "phones": len(out["phones"]), "load_ms": round(load)}), flush=True)
