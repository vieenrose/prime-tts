#!/usr/bin/env python3
"""results/*.jsonl -> Markdown tables. Usage: summarize.py file.jsonl..."""
import json
import sys

UTTS = ["short", "medium", "long"]


def label(r):
    if r["tag"] == "v2.1":
        return {"full-one-request": "v2.1 complet, 1 requête", "full-sentence-split": "v2.1 complet, par phrases",
                "acoustic-only": "v2.1 acoustique seul"}[r["variant"]]
    s = f"v3 {r['tag']} {'int8' if r['int8'] else 'fp32'}, {r['steps']} pas LSD, émission {r['emit']}"
    return s + ("" if r["chunked"] else ", sans découpage")


def concurrency(rows):
    print("\n**Flux concurrents (1 thread par flux, un cœur chacun)**\n")
    print("| configuration | énoncé | flux | RTF par flux (moy. / pire) | TTFA ms (moy. / pire) | débit agrégé (s audio / s) | RSS max par flux (MB) |")
    print("|---|---|---|---|---|---|---|")
    for tag in dict.fromkeys(r["tag"] for r in rows):
        for u in UTTS:
            g = [r for r in rows if r["tag"] == tag and r["utt"] == u]
            rtf = [r["rtf"] for r in g]
            ttfa = [r["ttfa_ms"] for r in g]
            thr = sum(r["audio_s"] / (r["total_ms"] / 1000) for r in g)
            print(f"| {tag} | {u} | {len(g)} | {sum(rtf) / len(g):.3f} / {max(rtf):.3f} | {sum(ttfa) / len(g):.0f} / {max(ttfa):.0f} "
                  f"| {thr:.2f} | {max(r['peak_rss_mb'] for r in g):.0f} |")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        rows = [json.loads(line) for line in open(path) if line.startswith("{")]
        print(f"\n### {path}")
        if rows[0]["tag"].startswith("conc"):
            concurrency(rows)
            continue
        for t in sorted({r["threads"] for r in rows}):
            print(f"\n**{t} thread(s)** : RTF puis TTFA médian en ms, pour court / moyen / long\n")
            print("| configuration | RTF C | RTF M | RTF L | TTFA C | TTFA M | TTFA L | RSS max (MB) |")
            print("|---|---|---|---|---|---|---|---|")
            groups = {}
            for r in rows:
                if r["threads"] == t:
                    groups.setdefault(label(r), {})[r["utt"]] = r
            for name, g in groups.items():
                rtf = [f"{g[u]['rtf']:.3f}" for u in UTTS]
                ttfa = [f"{g[u]['ttfa_ms']:.0f}" for u in UTTS]
                print(f"| {name} | " + " | ".join(rtf + ttfa) + f" | {max(g[u]['peak_rss_mb'] for u in UTTS):.0f} |")
        print("\n**Détail par composant (v3, ms, médianes)**\n")
        print("| configuration | threads | énoncé | audio s | chunks | phones | frontend | prefill | pas/frame | LSD/frame | décodeur/frame | total | sous-alim. |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            if r["tag"] != "v2.1" and r["steps"] == 1 and r["emit"] == 1:
                print(f"| {label(r)} | {r['threads']} | {r['utt']} | {r['audio_s']:.2f} | {r['chunks']} | {r['phones']} "
                      f"| {r['frontend_ms']:.1f} | {r['prefill_ms']:.0f} | {r['step_ms']:.2f} | {r['lsd_ms_per_frame']:.2f} "
                      f"| {r['dec_ms_per_frame']:.2f} | {r['total_ms']:.0f} | {r['underrun_ms']:.0f} |")
