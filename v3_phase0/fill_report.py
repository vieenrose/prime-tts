#!/usr/bin/env python3
"""Fill the @@...@@ table markers of PHASE0_BENCHMARK_REPORT.md from results/*.jsonl."""
import contextlib
import io
import json
import pathlib
import re

import summarize

here = pathlib.Path(__file__).parent
report = here / "PHASE0_BENCHMARK_REPORT.md"


def rows(name):
    return [json.loads(line) for line in open(here / "results" / name) if line.startswith("{")]


def tables(host):
    out = []
    data = rows(host + ".jsonl")
    for t in sorted({r["threads"] for r in data}):
        out += [f"**{t} thread(s)**\n", "| configuration | RTF C | RTF M | RTF L | TTFA C | TTFA M | TTFA L | RSS max (MB) |",
                "|---|---|---|---|---|---|---|---|"]
        groups = {}
        for r in data:
            if r["threads"] == t:
                groups.setdefault(summarize.label(r), {})[r["utt"]] = r
        for name, g in groups.items():
            cells = [f"{g[u]['rtf']:.3f}" for u in summarize.UTTS] + [f"{g[u]['ttfa_ms']:.0f}" for u in summarize.UTTS]
            out.append(f"| {name} | " + " | ".join(cells) + f" | {max(g[u]['peak_rss_mb'] for u in summarize.UTTS):.0f} |")
        out.append("")
    return "\n".join(out).rstrip()


def concurrency(name):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        summarize.concurrency(rows(name))
    return buf.getvalue().split("\n", 3)[3].rstrip()


def detail(hosts):
    out = ["| machine | modèle | threads | frontend ms | prefill ms | pas ms/frame | LSD ms/frame | décodeur ms/frame | total ms |",
           "|---|---|---|---|---|---|---|---|---|"]
    for host, title in hosts:
        for r in rows(host + ".jsonl"):
            if r["tag"] != "v2.1" and r["utt"] == "long" and r["steps"] == 1 and r["emit"] == 1 and r["chunked"]:
                out.append(f"| {title} | {r['tag']} {'int8' if r['int8'] else 'fp32'} | {r['threads']} | {r['frontend_ms']:.1f} "
                           f"| {r['prefill_ms']:.0f} | {r['step_ms']:.2f} | {r['lsd_ms_per_frame']:.2f} "
                           f"| {r['dec_ms_per_frame']:.2f} | {r['total_ms']:.0f} |")
    return "\n".join(out)


have_x5 = (here / "results" / "x5.jsonl").exists()
values = {"SPARK": tables("spark"), "NANO": tables("nano"), "NANOCONC": concurrency("nano_conc.jsonl"),
          "DETAIL": detail([("spark", "Spark"), ("nano", "Nano")] + ([("x5", "S905X5")] if have_x5 else []))}
text = report.read_text(encoding="utf-8")
if have_x5:
    values["X5"] = tables("x5") + "\n\n### 4 flux simultanés\n\n" + concurrency("x5_conc.jsonl")
for key, value in values.items():
    text = re.sub(f"@@{key}@@", lambda _: value, text)
report.write_text(text, encoding="utf-8")
print("markers left:", re.findall(r"@@\w+@@", text))
