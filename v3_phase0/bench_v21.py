#!/usr/bin/env python3
"""PrimeTTS v2.1 baselines on the same utterances, threads and protocol (10 runs after 3 warmups).

Uses the torch-free pipeline deployed in the Jetson demo (tts.py + prime_frontend.py, not vendored:
copy them next to this script, see README). Modes:
  full      text_norm + g2pw_int8 + g2p_en + v2.1 ONNX; whole text as ONE request and,
            separately, split into sentences as the demo does (TTFA = first sentence ready)
  acoustic  v2.1 ONNX only (ids come from --ids, written by a `full` run)
"""
import argparse
import json
import resource
import statistics as st
import time

import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["full", "acoustic"])
ap.add_argument("--model", required=True)
ap.add_argument("--g2pw")
ap.add_argument("--res")
ap.add_argument("--utts", required=True)
ap.add_argument("--ids", required=True)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--runs", type=int, default=10)
ap.add_argument("--warmup", type=int, default=3)
a = ap.parse_args()

utts = [line.rstrip("\n").split("\t") for line in open(a.utts, encoding="utf-8") if line.strip()]


def report(name, variant, audio, totals, ttfas, extra=None):
    total = st.median(totals)
    print(json.dumps({"tag": "v2.1", "utt": name, "variant": variant, "threads": a.threads, "audio_s": round(audio, 2),
                      "total_ms": round(total, 1), "rtf": round(total / 1000 / audio, 4),
                      "ttfa_ms": round(st.median(ttfas), 1), "ttfa_max_ms": round(max(ttfas), 1),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                      **(extra or {})}), flush=True)


if a.mode == "acoustic":
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    ids = json.load(open(a.ids))
    for name, _, _ in utts:
        feed = {k: np.array(v, dtype=np.float32 if k.endswith("scale") else np.int64) for k, v in ids[name].items()}
        times = []
        for i in range(a.warmup + a.runs):
            t0 = time.perf_counter()
            wav = sess.run(["wav"], feed)[0]
            if i >= a.warmup:
                times.append((time.perf_counter() - t0) * 1e3)
        report(name, "acoustic-only", wav.size / 16000, times, times)
else:
    from tts import Tts, split_sentences
    from prime_frontend import blank_interleave

    tts = Tts(a.model, a.g2pw, a.res, threads=a.threads)
    ids = {}
    for name, _, text in utts:
        out = tts.frontend.convert(text)
        x = [blank_interleave(out["phone_ids"])]
        ids[name] = {"x": x, "tone": [blank_interleave(out["tones"])], "lang": [blank_interleave(out["langs"])],
                     "x_lengths": [len(x[0])], "sid": [0], "noise_scale": [0.667], "length_scale": [1.0]}
        full_t, fe_t, split_t, first_t = [], [], [], []
        for i in range(a.warmup + a.runs):
            t0 = time.perf_counter()
            tts.frontend.convert(text)
            fe = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            wav, _dt = tts.synth_sentence(text)
            full = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            first, audio = None, 0
            sentences = split_sentences(text)
            for s in sentences:
                w, _dt = tts.synth_sentence(s)
                first = first or (time.perf_counter() - t0) * 1e3
                audio += len(w)
            whole = (time.perf_counter() - t0) * 1e3
            if i >= a.warmup:
                full_t.append(full), fe_t.append(fe), split_t.append(whole), first_t.append(first)
        report(name, "full-one-request", len(wav) / 16000, full_t, full_t,
               {"frontend_ms": round(st.median(fe_t), 1), "phones": len(out["phone_ids"])})
        report(name, "full-sentence-split", audio / 16000, split_t, first_t, {"sentences": len(sentences)})
    json.dump(ids, open(a.ids, "w"))
